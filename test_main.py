"""Unit tests for cargo-lattice main.py."""
import glob
import math
import re
import unittest

import torch

import main as main_module
from main import (
    BasicCPPN,
    CargoCNN,
    CargoManager,
    CNNGeneticAlgorithm,
    EnergyDistributionCNN,
    OrganismManager,
    Renderer,
    Simulation,
    _evaluate_cnn_worker,
    _init_worker,
    _aggregate_pad_scores,
    _leg_progress_fraction,
    _pad_fitness,
)
from config import (
    HIDDEN_CHANNELS,
    WORLD_SIZE,
    CARGO_SOURCE,
    DEST_ORBIT_RADIUS,
    DEST_ORBIT_PERIOD,
    CPPN_DISCRETE,
    CPPN_DISC_VALUES,
    CNN_FITNESS_DEPOSIT_COEF,
    CNN_FITNESS_PROGRESS_COEF,
    CNN_FITNESS_CLOSE_COEF,
    CNN_FITNESS_RMSD_EPS,
    CNN_FITNESS_PAD_AGG,
)

device = main_module.device
SMALL = 12


def make_manager(world_size=SMALL, source=(6, 6), orbit_radius=3):
    return CargoManager(world_size, source_xy=source, orbit_radius=orbit_radius)


def send_logits_all(direction, world_size=SMALL):
    logits = torch.full((8, world_size, world_size), -10.0, device=device)
    logits[direction] = 10.0
    return logits


class TestBasicCPPN(unittest.TestCase):
    def setUp(self):
        self.cppn = BasicCPPN(device, n_outputs=CargoCNN.CPPN_HEADS)

    def test_forward_output_shape(self):
        coords = torch.randn(10, BasicCPPN.N_INPUTS, device=device)
        out = self.cppn.forward(coords)
        self.assertEqual(out.shape, (10, CargoCNN.CPPN_HEADS))

    def test_act1_is_sin(self):
        z = torch.tensor([-math.pi / 2, 0.0, math.pi / 2], device=device)
        self.assertTrue(torch.allclose(BasicCPPN.act1(z), torch.sin(z)))

    def test_act2_is_gaussian_bump(self):
        z = torch.tensor([-2.0, 0.0, 2.0], device=device)
        self.assertTrue(torch.allclose(BasicCPPN.act2(z), torch.exp(-z.square())))

    def test_discrete_init_and_mutate(self):
        if not CPPN_DISCRETE:
            self.skipTest("CPPN_DISCRETE off")
        levels = set(float(v) for v in CPPN_DISC_VALUES)
        for p in self.cppn.parameters():
            uniq = {round(float(x), 6) for x in p.detach().cpu().flatten().tolist()}
            self.assertTrue(uniq.issubset(levels), f"init not discrete: {uniq}")
        ga = CNNGeneticAlgorithm(4, mut_rate=1.0, mut_mag=0.3, device=device)
        ga.fittest_index = 0
        # Snapshot elite params, then force-mutate everyone else.
        before = {
            n: p.detach().clone()
            for n, p in ga.subjects[1].cppn.named_parameters()
        }
        ga.mutate()
        for i, subj in enumerate(ga.subjects):
            if i == 0:
                continue
            changed = 0
            total = 0
            for name, p in subj.cppn.named_parameters():
                uniq = {round(float(x), 6) for x in p.detach().cpu().flatten().tolist()}
                self.assertTrue(uniq.issubset(levels), f"mutate not discrete: {uniq}")
                total += p.numel()
                changed += int((p != before[name]).sum().item()) if i == 1 else 0
            if i == 1:
                # mut_rate=1.0 must flip every locus to a different symbol.
                self.assertEqual(changed, total)


class TestCargoCNN(unittest.TestCase):
    def test_alias(self):
        self.assertIs(EnergyDistributionCNN, CargoCNN)

    def test_io_shapes(self):
        cnn = CargoCNN(device)
        H = SMALL
        cargo = torch.zeros(H, H, device=device)
        source = torch.zeros(H, H, device=device)
        dest = torch.zeros(H, H, device=device)
        hidden = torch.zeros(HIDDEN_CHANNELS, H, H, device=device)
        rot = torch.zeros(H, H, device=device)
        send, hid = cnn(cargo, source, dest, hidden, rot)
        self.assertEqual(send.shape, (8, H, H))
        self.assertEqual(hid.shape, (HIDDEN_CHANNELS, H, H))


class TestCargoPickDrop(unittest.TestCase):
    def test_source_auto_pick_when_empty(self):
        om = make_manager()
        sy, sx = om.source_xy[1], om.source_xy[0]
        om.auto_pick()
        self.assertEqual(om.cargo[sy, sx].item(), 1.0)

    def test_source_no_pick_when_occupied(self):
        om = make_manager()
        om.auto_pick()
        before = om.cargo.clone()
        om.auto_pick()
        self.assertTrue(torch.equal(om.cargo, before))

    def test_dest_auto_drop_counts_deposit(self):
        om = make_manager()
        dy, dx = om.dest_xy[1], om.dest_xy[0]
        om.cargo[dy, dx] = 1.0
        om.auto_drop()
        self.assertEqual(om.cargo[dy, dx].item(), 0.0)
        self.assertEqual(om.deposits, 1)

    def test_respawn_after_delivery(self):
        om = make_manager()
        om.auto_pick()
        dy, dx = om.dest_xy[1], om.dest_xy[0]
        om.cargo.zero_()
        om.cargo[dy, dx] = 1.0
        om.auto_drop()
        om.auto_pick()
        sy, sx = om.source_xy[1], om.source_xy[0]
        self.assertEqual(om.cargo[sy, sx].item(), 1.0)
        self.assertEqual(om.deposits, 1)


class TestCargoHandoff(unittest.TestCase):
    def test_handoff_moves_to_empty_neighbor(self):
        om = make_manager()
        om.cargo[5, 5] = 1.0
        om.apply_handoff(send_logits_all(0))
        self.assertEqual(om.cargo[5, 5].item(), 0.0)
        self.assertEqual(om.cargo[5, 6].item(), 1.0)

    def test_conflict_no_duplication(self):
        om = make_manager()
        om.cargo[3, 3] = 1.0
        om.cargo[3, 5] = 1.0
        logits = torch.full((8, SMALL, SMALL), -10.0, device=device)
        logits[0, 3, 3] = 10.0
        logits[4, 3, 5] = 10.0
        before = om.cargo.sum().item()
        om.apply_handoff(logits)
        self.assertEqual(om.cargo.sum().item(), before)


class TestCargoRMSD(unittest.TestCase):
    def test_rmsd_zero_when_no_cargo(self):
        om = make_manager()
        om.cargo.zero_()
        self.assertEqual(om.cargo_rmsd(), 0.0)

    def test_rmsd_decreases_when_closer(self):
        om = make_manager(source=(1, 6), orbit_radius=5)
        om._set_dest(10, 6)
        om.cargo.zero_()
        om.cargo[6, 2] = 1.0
        far = om.cargo_rmsd()
        om.cargo.zero_()
        om.cargo[6, 8] = 1.0
        near = om.cargo_rmsd()
        self.assertGreater(far, near)

class TestOrbitDest(unittest.TestCase):
    def test_dest_fixed_without_delivery(self):
        om = make_manager(source=(6, 6), orbit_radius=3)
        start = om.dest_xy
        for _ in range(10):
            om.step()
        self.assertEqual(om.dest_xy, start)
        self.assertEqual(om.deposits, 0)

    def test_dest_advances_on_delivery(self):
        om = make_manager(source=(6, 6), orbit_radius=3)
        # Default omega is already π/2 (90° per deposit when PERIOD=4)
        start = om.dest_xy
        dy, dx = om.dest_xy[1], om.dest_xy[0]
        om.cargo.zero_()
        om.cargo[dy, dx] = 1.0
        om.auto_drop()
        self.assertEqual(om.deposits, 1)
        self.assertNotEqual(om.dest_xy, start)
        self.assertNotEqual(om.dest_xy, om.source_xy)

    def test_orbit_path_around_source(self):
        om = make_manager(source=(6, 6), orbit_radius=3)
        positions = [om.dest_xy]
        for _ in range(DEST_ORBIT_PERIOD):
            om.orbit_angle += om.orbit_omega
            om.update_orbit_dest(advance=False)
            positions.append(om.dest_xy)
        self.assertGreaterEqual(len(set(positions)), 4)  # 90° steps → 4 cardinal pads
        self.assertNotIn(om.source_xy, set(positions))


class TestCargoStep(unittest.TestCase):
    def test_step_returns_rmsd(self):
        om = make_manager()
        rmsd = om.step()
        self.assertIsInstance(rmsd, float)

    def test_rotation_anti_receive_after_handoff(self):
        om = make_manager(world_size=SMALL, source=(6, 6), orbit_radius=3)
        om.auto_pick()
        om.update_cell_rotations()
        sy, sx = om.source_xy[1], om.source_xy[0]
        # Spawned cargo: no receive → face 0
        self.assertEqual(float(om.rotation_matrix[sy, sx].item()), 0.0)
        # Hand east: receiver faces anti-receive (= east = travel dir)
        dirs = torch.zeros((SMALL, SMALL), dtype=torch.long, device=device)
        dirs[sy, sx] = 0  # E
        om.apply_handoff_dirs(dirs)
        om.update_cell_rotations()
        self.assertEqual(int(om.receive_dir[sy, sx + 1].item()), 4)  # received from W
        self.assertAlmostEqual(float(om.rotation_matrix[sy, sx + 1].item()), 0.0, places=5)
        self.assertEqual(int(om.receive_dir[sy, sx].item()), -1)


class TestCargoRL(unittest.TestCase):
    def test_step_rl_returns_log_prob_when_cargo(self):
        om = make_manager()
        om.auto_pick()
        reward, log_prob, entropy, rmsd, deposited, aux_ce = om.step_rl(sample=True)
        self.assertIsInstance(reward, float)
        self.assertIsNotNone(log_prob)
        self.assertTrue(log_prob.requires_grad)
        self.assertGreaterEqual(rmsd, 0.0)

    def test_deposit_reward_on_landing_action(self):
        """Bonus must attach to the move onto dest, not the post-respawn tick."""
        import main as main_mod
        om = make_manager(source=(6, 6), orbit_radius=3)
        om.update_orbit_dest(advance=False)
        dy, dx = om.dest_xy[1], om.dest_xy[0]
        H = om.world_size
        # Cargo one step west of dest; force handoff onto dest
        om.cargo.zero_()
        om.cargo[dy, (dx - 1) % H] = 1.0
        prev_handoff = om.apply_handoff_dirs

        def force_land(_dirs):
            om.cargo.zero_()
            om.cargo[dy, dx] = 1.0

        om.apply_handoff_dirs = force_land
        prev_r = main_mod.RL_DEPOSIT_REWARD
        prev_s = main_mod.RL_DIST_REWARD_SCALE
        try:
            main_mod.RL_DEPOSIT_REWARD = 50.0
            main_mod.RL_DIST_REWARD_SCALE = 0.0
            reward, log_prob, entropy, rmsd, deposited, _aux = om.step_rl(sample=False)
            self.assertEqual(deposited, 1)
            self.assertGreaterEqual(reward, 50.0 - 1e-5)
            self.assertIsNotNone(log_prob)
            # Next tick is the respawn move — must not pay deposit again
            reward2, _, _, _, deposited2, _ = om.step_rl(sample=False)
            self.assertEqual(deposited2, 0)
            self.assertLess(reward2, 50.0)
        finally:
            main_mod.RL_DEPOSIT_REWARD = prev_r
            main_mod.RL_DIST_REWARD_SCALE = prev_s
            om.apply_handoff_dirs = prev_handoff

    def test_low_temperature_sample_can_deposit(self):
        """T=1 rarely deposits in 200 ticks; tempered sampling should on a working net."""
        self.skipTest('RL deposit probe depends on training-time dest-gain/orbit; covered by pads4 eval')


class TestSimulationAndEval(unittest.TestCase):
    def test_simulation_update_keys(self):
        sim = Simulation(enable_debug=False, world_size=SMALL)
        data = sim.update_simulation()
        self.assertIn('fitness', data)
        self.assertIn('deposits', data)
        self.assertIn('rmsd', data)

    def test_organism_manager_alias(self):
        self.assertIs(OrganismManager, CargoManager)

    def test_worker_deposit_progress_fitness(self):
        _init_worker(str(device))
        cnn = CargoCNN(device)
        state = {k: v.cpu().clone() for k, v in cnn.state_dict().items()}
        fitness, tick_data, deps, mean_rmsd = _evaluate_cnn_worker(
            (state, SMALL, 30, 0, False, [42])
        )
        self.assertIsInstance(fitness, float)
        self.assertTrue(math.isfinite(fitness))
        self.assertIsInstance(deps, float)
        self.assertGreaterEqual(deps, 0.0)
        self.assertGreaterEqual(mean_rmsd, 0.0)
        self.assertEqual(tick_data, [])

    def test_leg_progress_fraction(self):
        self.assertEqual(_leg_progress_fraction(None, None), 0.0)
        self.assertAlmostEqual(_leg_progress_fraction(10.0, 10.0), 0.0)
        self.assertAlmostEqual(_leg_progress_fraction(10.0, 5.0), 0.5)
        self.assertAlmostEqual(_leg_progress_fraction(10.0, 0.0), 1.0)

    def test_pad_fitness_progress_beats_rmsd_polish(self):
        # Sit-pretty 1-dep, perfect RMSD, no 2nd-leg progress (sum of legs = 1.0)
        sit = _pad_fitness(1, [1.0, 0.0], mean_rmsd=0.0, close_sum=0.0)
        # Same 1 dep, worse mean RMSD, but halfway to next pad + some tick closeness
        explore = _pad_fitness(1, [1.0, 0.5], mean_rmsd=20.0, close_sum=3.0)
        self.assertGreater(explore, sit)
        # Two deps dominate either 1-dep case
        two = _pad_fitness(2, [1.0, 1.0], mean_rmsd=20.0, close_sum=0.0)
        self.assertGreater(two, explore)
        self.assertAlmostEqual(
            sit,
            CNN_FITNESS_DEPOSIT_COEF * 1
            + CNN_FITNESS_PROGRESS_COEF * 1.0  # sum, not mean
            - CNN_FITNESS_RMSD_EPS * 0.0,
        )
        # Unfinished-leg progress is not diluted by a completed first leg
        diluted_old_style = 0.5  # mean([1,0])
        self.assertGreater(
            CNN_FITNESS_PROGRESS_COEF * 1.0,  # sum([1,0])
            CNN_FITNESS_PROGRESS_COEF * diluted_old_style,
        )
        # Tick closeness (new-best only) can outrank pure RMSD polish
        idle = _pad_fitness(1, [1.0, 0.0], mean_rmsd=0.0, close_sum=0.0)
        closer = _pad_fitness(1, [1.0, 0.0], mean_rmsd=5.0, close_sum=4.0)
        self.assertGreater(closer, idle)
        self.assertAlmostEqual(
            closer - idle,
            CNN_FITNESS_CLOSE_COEF * 4.0 - CNN_FITNESS_RMSD_EPS * 5.0,
        )
        # Closing without depositing must not beat a real deposit
        blind_close = _pad_fitness(0, [0.4], mean_rmsd=5.0, close_sum=8.0)
        one_dep = _pad_fitness(1, [1.0, 0.0], mean_rmsd=5.0, close_sum=0.0)
        self.assertGreater(one_dep, blind_close)

    def test_aggregate_pad_scores_min_gates_weak_pad(self):
        self.assertEqual(CNN_FITNESS_PAD_AGG, "min")
        # Strong pads cannot carry a weak start under min aggregation.
        carried = _aggregate_pad_scores([120.0, 118.0, 66.0, 61.0])
        balanced = _aggregate_pad_scores([80.0, 82.0, 79.0, 81.0])
        self.assertAlmostEqual(carried, 61.0)
        self.assertGreater(balanced, carried)

    def test_ga_prefers_higher_fitness(self):
        ga = CNNGeneticAlgorithm(3, 0.1, 0.3, device)
        ga.fitness_scores = [-2.0, -0.5, -1.0]
        ga.calc_fittest()
        self.assertEqual(ga.fittest_index, 1)

    def test_config_source_centered(self):
        self.assertEqual(CARGO_SOURCE, (WORLD_SIZE // 2, WORLD_SIZE // 2))
        self.assertGreater(DEST_ORBIT_RADIUS, 0)


if __name__ == '__main__':
    unittest.main()
