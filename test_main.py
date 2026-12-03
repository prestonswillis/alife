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
    CNN_FITNESS_RMSD_EPS,
    CNN_FITNESS_PAD_AGG,
    CNN_FITNESS_SOFTMIN_GATE,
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
        self.assertEqual(cnn.IN_CHANNELS, 3 + HIDDEN_CHANNELS)
        anode_mask = torch.zeros(H, H, device=device)
        anode_value = torch.zeros(H, H, device=device)
        cathode_mask = torch.zeros(H, H, device=device)
        hidden = torch.zeros(HIDDEN_CHANNELS, H, H, device=device)
        rot = torch.zeros(H, H, device=device)
        field = cnn(anode_mask, anode_value, cathode_mask, hidden, rot)
        self.assertEqual(field.shape, (HIDDEN_CHANNELS, H, H))
        self.assertTrue(float(field.abs().max()) <= 1.0)  # tanh-bounded

    def test_conv1_zero_pads_edges(self):
        from oriented_conv import conv1_forward
        cnn = CargoCNN(device)
        H = SMALL
        x = torch.zeros(cnn.IN_CHANNELS, H, H, device=device)
        x[0, :, H - 1] = 1.0  # signal only on the far edge
        w = torch.ones_like(cnn.conv1.weight)
        b = torch.zeros_like(cnn.conv1.bias)
        rot = torch.zeros(H, H, device=device)
        out = conv1_forward(x, w, b, rot, cnn._bucket_offsets)
        # Column 0 must not see column H-1 (no toroidal wrap).
        self.assertAlmostEqual(float(out[:, :, 0].abs().max()), 0.0, places=6)

    def test_gradient_handoff_climbs_field(self):
        om = make_manager()
        H = om.world_size
        om.cargo.zero_()
        om.cargo[3, 3] = 1.0
        h = torch.zeros(H, H, device=device)
        h[3, 4] = 0.9  # uphill east
        om.apply_gradient_handoff(h)
        self.assertEqual(om.cargo[3, 3].item(), 0.0)
        self.assertEqual(om.cargo[3, 4].item(), 1.0)

    def test_gradient_handoff_stays_without_uphill(self):
        om = make_manager()
        H = om.world_size
        om.cargo.zero_()
        om.cargo[3, 3] = 1.0
        h = torch.full((H, H), 0.5, device=device)
        h[3, 3] = 0.8  # local peak → stay
        om.apply_gradient_handoff(h)
        self.assertEqual(om.cargo[3, 3].item(), 1.0)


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
        # Ring 0 (east) beats ring 4 (west) for the shared cell.
        self.assertEqual(om.cargo[3, 4].item(), 1.0)
        self.assertEqual(om.cargo[3, 3].item(), 0.0)
        self.assertEqual(om.cargo[3, 5].item(), 1.0)
        self.assertEqual(int(om.receive_dir[3, 4].item()), 4)

    def test_wall_and_occupied_neighbor_stay(self):
        om = make_manager()
        om.cargo[0, 0] = 1.0
        om.cargo[0, 1] = 1.0
        dirs = torch.full((SMALL, SMALL), -1, dtype=torch.long, device=device)
        dirs[0, 0] = 6  # north, off the grid
        dirs[0, 1] = 4  # west, into occupied (0, 0)
        om.apply_handoff_dirs(dirs)
        self.assertEqual(om.cargo[0, 0].item(), 1.0)
        self.assertEqual(om.cargo[0, 1].item(), 1.0)
        self.assertTrue(torch.all(om.receive_dir < 0))


class TestAdder(unittest.TestCase):
    def test_ports_masks_and_rewritten_drive(self):
        om = make_manager()
        om.set_excitable(False)
        om.place_adder_ports()
        self.assertEqual(int(om.anode_mask.sum().item()), 2)
        self.assertEqual(int(om.cathode_mask.sum().item()), 1)
        a1, a2 = om.anode_xy
        cat = om.cathode_xy
        self.assertNotEqual(a1, a2)
        self.assertNotIn(cat, (a1, a2))
        self.assertGreater(cat[0], a1[0])
        self.assertGreater(a2[0], cat[0])
        om.set_drive(0.0, 0.5)
        om.step()
        self.assertEqual(float(om.anode_mask[a1[1], a1[0]].item()), 1.0)
        self.assertEqual(float(om.anode_value[a1[1], a1[0]].item()), 0.0)
        self.assertEqual(float(om.anode_value[a2[1], a2[0]].item()), 0.5)
        om.anode_value.zero_()
        om.set_drive(-0.4, 0.8)
        om.anode_value.zero_()
        om.step()
        self.assertAlmostEqual(float(om.anode_value[a1[1], a1[0]].item()), -0.4, places=5)
        self.assertAlmostEqual(float(om.anode_value[a2[1], a2[0]].item()), 0.8, places=5)

    def test_cathode_reads_field_and_sees_both_masks(self):
        om = make_manager()
        om.set_excitable(False)  # these fakes replace the learned CNN, not the medium

        def copy_cathode(anode_mask, anode_value, cathode_mask, field, rot):
            out = torch.zeros_like(field)
            out[0] = cathode_mask
            return out

        om.cargo_cnn = copy_cathode
        om.begin_episode()
        om.step()
        self.assertAlmostEqual(om.read_cathode(), 1.0, places=5)

        def mean_drive(anode_mask, anode_value, cathode_mask, field, rot):
            total = (anode_value * anode_mask).sum() / anode_mask.sum().clamp(min=1.0)
            out = torch.zeros_like(field)
            out[0] = total
            return out

        om.cargo_cnn = mean_drive
        om.set_drive(0.4, -0.2)
        om.begin_episode()
        om.step()
        self.assertAlmostEqual(om.read_cathode(), 0.1, places=5)
        om.set_drive(1.0, 1.0)
        om.step()
        self.assertAlmostEqual(om.read_cathode(), 1.0, places=5)

    def test_worker_scores_closeness(self):
        from main import _evaluate_cnn_worker

        cnn = CargoCNN(device)
        state = {
            k: v.detach().cpu()
            for k, v in cnn.state_dict().items()
            if k.startswith("conv1.") or k.startswith("conv2.")
        }
        prev = main_module._worker_device
        main_module._worker_device = device
        try:
            fitness, _ticks, err, _rmsd = _evaluate_cnn_worker((
                state, 12, 4, 0, False, [1],
            ))
        finally:
            main_module._worker_device = prev
        self.assertGreaterEqual(fitness, -1.0)
        self.assertLessEqual(fitness, 1.0)
        self.assertGreaterEqual(err, 0.0)
        self.assertAlmostEqual(fitness + err, 1.0, places=5)

    def test_target_is_difference_and_loss_reaches_weights(self):
        from main import (
            _adder_target, _cathode_prediction, _calm_field_init,
            _diffusion_baseline_score, _silent_baseline_score, train_field_difference,
        )

        self.assertAlmostEqual(_adder_target(1.0, -1.0), 1.0)
        self.assertAlmostEqual(_adder_target(0.4, -0.2), 0.3)
        self.assertAlmostEqual(abs(0.5 * (1.0 + -1.0) - _adder_target(1.0, -1.0)), 1.0)
        self.assertLess(_diffusion_baseline_score(), _silent_baseline_score())

        cnn = CargoCNN(device)
        _calm_field_init(cnn)
        om = make_manager()
        pred = _cathode_prediction(cnn, om, 1.0, -1.0, 4)
        loss = (pred - _adder_target(1.0, -1.0)) ** 2
        loss.backward()
        grads = [
            p.grad for p in list(cnn.conv1.parameters()) + list(cnn.conv2.parameters())
            if p.grad is not None
        ]
        self.assertTrue(grads)
        self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.0)

        import glob
        import os
        import tempfile
        import torch
        with tempfile.TemporaryDirectory() as td:
            trained = train_field_difference(steps=2, world_size=SMALL, lr=1e-3, save_dir=td)
            saved = torch.load(glob.glob(os.path.join(td, "*.pt"))[0], map_location="cpu", weights_only=False)
        self.assertTrue(any(p.requires_grad for p in trained.conv1.parameters()))
        self.assertTrue(hasattr(trained, "cppn"))
        self.assertFalse(any(p.requires_grad for p in trained.cppn.parameters()))
        self.assertFalse(any(k.startswith("cppn.") for k in saved))

    def test_field_checkpoint_has_weight_id(self):
        import os
        import tempfile
        from es_hyperneat import gene_code_of_file, weight_code

        cnn = CargoCNN(device)
        state = {k: v.detach().cpu() for k, v in cnn.state_dict().items()}
        code = weight_code(state)
        self.assertTrue(code.startswith("W-"))
        self.assertNotEqual(code, "--------")
        state["conv1.weight"] = state["conv1.weight"] + 0.1
        self.assertNotEqual(weight_code(state), code)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cnn_field_test_gen1_0.100000.pt")
            torch.save(state, path)
            self.assertEqual(gene_code_of_file(path), weight_code(state))

    def test_old_checkpoint_shape_is_skipped(self):
        from main import _load_matching_state

        cnn = CargoCNN(device)
        bad = {"conv1.weight": torch.zeros(32, 2, 3, 3)}
        skipped = _load_matching_state(cnn, bad)
        self.assertEqual(skipped, 1)
        self.assertEqual(tuple(cnn.conv1.weight.shape)[1], cnn.IN_CHANNELS)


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
        import config as cfg
        om = make_manager(source=(6, 6), orbit_radius=3)
        start = om.dest_xy
        dy, dx = om.dest_xy[1], om.dest_xy[0]
        om.cargo.zero_()
        om.cargo[dy, dx] = 1.0
        if cfg.DEST_ADVANCE_ON_DEPOSIT:
            om.auto_drop()
            self.assertEqual(om.deposits, 1)
            self.assertNotEqual(om.dest_xy, start)
            self.assertNotEqual(om.dest_xy, om.source_xy)
        else:
            om.auto_drop()
            self.assertEqual(om.deposits, 1)
            self.assertEqual(om.dest_xy, start)  # no 90° hop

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


@unittest.skip("RL path needs send heads; disabled in continuous-field mode")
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
        self.assertIn('cathode', data)
        self.assertIn('target', data)
        self.assertIn('anode_value', data)
        self.assertIn('rmsd', data)
        # Excitable mux (default): target is the live source pulse waveform routed to C1 ([0, +0.5]).
        self.assertGreaterEqual(data['target'], 0.0)
        self.assertLessEqual(data['target'], 0.5)
        # Learned medium: the task is (a - b) / 2.
        sim.organism_manager.set_excitable(False)
        sim.organism_manager.set_drive(0.5, -0.25)
        self.assertAlmostEqual(sim.frame()['target'], 0.5 * (0.5 - -0.25), places=5)

    def test_organism_manager_alias(self):
        self.assertIs(OrganismManager, CargoManager)

    def test_worker_deposit_fitness(self):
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

    def test_pad_fitness_deposit_dominates_rmsd(self):
        from unittest import mock
        import main as M
        with mock.patch.object(M, "CNN_FITNESS_PAD_AGG", "softmin"):  # legacy deposit formula
            idle = _pad_fitness(0, mean_rmsd=0.0)
            one = _pad_fitness(1, mean_rmsd=20.0)
            two = _pad_fitness(2, mean_rmsd=20.0)
            self.assertGreater(one, idle)
            self.assertGreater(two, one)
        self.assertAlmostEqual(
                one,
                CNN_FITNESS_DEPOSIT_COEF - CNN_FITNESS_RMSD_EPS * 20.0,
            )

    def test_fitness_pads_east_west_only(self):
        from main import _fitness_pad_indices
        from config import CNN_FITNESS_PAD_INDICES
        self.assertEqual(tuple(CNN_FITNESS_PAD_INDICES), (0, 2))
        self.assertEqual(_fitness_pad_indices(), (0, 2))

    def test_episode_fitness_min_plus_mean(self):
        from unittest import mock
        import main as M
        with mock.patch.object(M, "CNN_FITNESS_PAD_AGG", "episode"):
            both = [_pad_fitness(1, 0.2, 50, 200), _pad_fitness(1, 0.2, 50, 200)]
            one = [_pad_fitness(1, 0.2, 50, 200), _pad_fitness(0, 0.2, None, 200)]
            # Solving only one dest must score below solving both.
            self.assertGreater(M._aggregate_pad_scores(both), M._aggregate_pad_scores(one))
            # Faster delivery scores higher than slow delivery.
            self.assertGreater(_pad_fitness(1, 0.2, 10, 200), _pad_fitness(1, 0.2, 190, 200))

    def test_softmin_makes_first_deposit_visible(self):
        from unittest import mock
        import main as M
        self.assertEqual(CNN_FITNESS_PAD_AGG, "mean")
        self.assertAlmostEqual(CNN_FITNESS_SOFTMIN_GATE, 1.0)
        # One pad deposits, others idle — pure min would ignore the deposit.
        scores = [49.4, -0.6, -0.6, -0.6]  # ~50*1−0.1*6, and idle RMSD
        deps = [1, 0, 0, 0]
        with mock.patch.object(M, "CNN_FITNESS_PAD_AGG", "softmin"):
            soft = M._aggregate_pad_scores(scores, deps)
        pure_min = min(scores)
        pure_mean = sum(scores) / len(scores)
        self.assertGreater(soft, pure_min)
        self.assertLess(soft, pure_mean)
        # α = mean_deps = 0.25 → 0.75*mean + 0.25*min
        self.assertAlmostEqual(soft, 0.75 * pure_mean + 0.25 * pure_min)
        with mock.patch.object(M, "CNN_FITNESS_PAD_AGG", "softmin"):
            # Full gate → min
            full = M._aggregate_pad_scores([80.0, 82.0, 79.0, 50.0], [1, 1, 1, 1])
        self.assertAlmostEqual(full, 50.0)

    def test_ga_prefers_higher_fitness(self):
        ga = CNNGeneticAlgorithm(3, 0.1, 0.3, device)
        ga.fitness_scores = [-2.0, -0.5, -1.0]
        ga.calc_fittest()
        self.assertEqual(ga.fittest_index, 1)

    def test_config_source_centered(self):
        self.assertEqual(CARGO_SOURCE, (WORLD_SIZE // 2, WORLD_SIZE // 2))
        self.assertGreater(DEST_ORBIT_RADIUS, 0)


class TestESHyperNEAT(unittest.TestCase):
    def test_hyperneat_cnn_builds(self):
        from es_hyperneat import ESHyperNEATPopulation
        import config as cfg
        self.assertFalse(cfg.ES_EVOLVABLE_SUBSTRATE)
        pop = ESHyperNEATPopulation(device, pop_size=4, cargo_cnn_cls=CargoCNN)
        self.assertEqual(len(pop.subjects), 4)
        cnn = pop.subjects[0]
        self.assertEqual(tuple(cnn.conv1.weight.shape)[0], 32)
        H = 8
        cargo = torch.zeros(H, H, device=device)
        cargo[4, 4] = 1.0
        source = torch.zeros(H, H, device=device)
        dest = torch.zeros(H, H, device=device)
        dest[4, 6] = 1.0
        hidden = torch.zeros(HIDDEN_CHANNELS, H, H, device=device)
        rot = torch.zeros(H, H, device=device)
        field = cnn(cargo, source, dest, hidden, rot)
        self.assertEqual(tuple(field.shape), (HIDDEN_CHANNELS, H, H))

    def test_tell_and_step_breeds(self):
        from es_hyperneat import ESHyperNEATPopulation
        pop = ESHyperNEATPopulation(device, pop_size=4, cargo_cnn_cls=CargoCNN)
        fits = [0.0, 1.0, 0.5, -0.2]
        best, idx = pop.tell_and_step(fits)
        self.assertEqual(best, 1.0)
        self.assertEqual(idx, 1)
        self.assertEqual(pop.generation, 1)
        self.assertEqual(len(pop.subjects), 4)

    def test_save_load_genome(self):
        import tempfile
        from es_hyperneat import ESHyperNEATPopulation
        pop = ESHyperNEATPopulation(device, pop_size=4, cargo_cnn_cls=CargoCNN)
        pop.best_genome = pop._genome_list[0]
        pop.best_genome.fitness = 1.23
        with tempfile.TemporaryDirectory() as td:
            path = pop.save_best(1, 1.23, directory=td)
            self.assertTrue(path.endswith(".pt"))
            self.assertTrue(pop.load_genome_file(path))


if __name__ == '__main__':
    unittest.main()
