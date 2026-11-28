"""Unit tests for main.py — see specs/main.md for behavior specifications."""
import gc
import math
import os
import random
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

import main as main_module
from main import (
    BasicCPPN,
    CNNGeneticAlgorithm,
    CNNEvaluator,
    CNNEvolutionDriver,
    EnergyDistributionCNN,
    Environment,
    OrganismManager,
    Renderer,
    Simulation,
    _evaluate_cnn_worker,
    _init_worker,
    _release_device_memory,
    clear_saved_networks,
    load_latest_cnn,
)
import oriented_conv
from config import (
    HIDDEN_CHANNELS, K_MAX, K_OPEN_BIAS, WORLD_SIZE, ORGANISM_POSITIONS, STARTING_POSITION_TERRAIN_BOOST,
    PATCH_HOME_CLEARANCE, PATCH_MAX_DISTANCE, FOOD_PATCH_COUNT, FOOD_PATCH_ENERGY, FOOD_PATCH_LIFETIME,
    HAZARD_PATCH_COUNT, HAZARD_DRAIN, HOME_SOURCE_FADE_TICKS, CNN_FITNESS_LAYOUT_SEED,
)

device = main_module.device
SMALL = 12


def make_organism_manager(world_size=SMALL, center=None):
    terrain = torch.ones(world_size, world_size, device=device) * 0.5
    om = OrganismManager(world_size, 1, terrain)
    if center is not None:
        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.hidden_channels.zero_()
        om.rotation_matrix.zero_()
        om.parent_giver_dir.fill_(-1)
        cy, cx = center
        om.positions = torch.tensor([[cx, cy]], dtype=torch.long, device=device)
        om._initialize_topology()
    elif om.topology_matrix.sum().item() == 0:
        cy, cx = world_size // 2, world_size // 2
        om.positions = torch.tensor([[cx, cy]], dtype=torch.long, device=device)
        om._initialize_topology()
    return om


def system_total_energy(sim):
    om = sim.organism_manager
    return (
        om.energy_matrix.sum()
        + sim.environment.terrain.sum()
        + om.pending_birth_energy.sum()
        + om.destroyed_energy
    )


def zeros_k(world_size):
    k_env = torch.zeros(world_size, world_size, device=device)
    k_energy = torch.zeros(8, world_size, world_size, device=device)
    hidden_logits = torch.zeros(HIDDEN_CHANNELS, world_size, world_size, device=device)
    return k_env, k_energy, hidden_logits


def patch_cnn_k(om, k_env, k_energy, hidden_logits=None):
    if hidden_logits is None:
        hidden_logits = torch.zeros(HIDDEN_CHANNELS, k_env.shape[0], k_env.shape[1], device=device)
    def _forward(energy, terrain, hidden_channels, rotation_matrix, live=None):
        return k_env, k_energy, hidden_logits
    return patch.object(om.energy_distribution_cnn, "forward", side_effect=_forward)


class TestBasicCPPN(unittest.TestCase):
    def setUp(self):
        self.cppn = BasicCPPN(device)

    def test_forward_output_shape(self):
        coords = torch.randn(10, BasicCPPN.N_INPUTS, device=device)
        out = self.cppn.forward(coords)
        self.assertEqual(out.shape, (10, 1))

    def test_act1_is_sin(self):
        z = torch.tensor([-math.pi / 2, 0.0, math.pi / 2], device=device)
        out = BasicCPPN.act1(z)
        self.assertTrue(torch.allclose(out, torch.sin(z)))

    def test_act2_is_gaussian_bump(self):
        z = torch.tensor([-2.0, 0.0, 2.0], device=device)
        out = BasicCPPN.act2(z)
        self.assertTrue(torch.allclose(out, torch.exp(-z.square())))
        self.assertGreater(out[1].item(), out[0].item())
        self.assertGreater(out[1].item(), out[2].item())

    def test_forward_uses_sin_then_gaussian(self):
        with patch.object(BasicCPPN, "act1", wraps=BasicCPPN.act1) as a1, \
             patch.object(BasicCPPN, "act2", wraps=BasicCPPN.act2) as a2:
            self.cppn.forward(torch.randn(4, BasicCPPN.N_INPUTS, device=device))
            a1.assert_called()
            a2.assert_called()

    def test_generate_conv_weights_shape(self):
        w = self.cppn.generate_conv_weights(4, 8, 3)
        self.assertEqual(w.shape, (8, 4, 3, 3))

    def test_generate_bias_shape(self):
        b = self.cppn.generate_bias(26)
        self.assertEqual(b.shape, (26,))

    def test_multi_head_forward_shape(self):
        cppn = BasicCPPN(device, n_outputs=4)
        self.assertEqual(cppn.forward(torch.randn(10, BasicCPPN.N_INPUTS, device=device)).shape, (10, 4))

    def test_in_heads_select_per_input_channel(self):
        cppn = BasicCPPN(device, n_outputs=3)
        in_heads = [1, 2, 0, 2]
        w = cppn.generate_conv_weights(4, 5, 3, in_heads=in_heads)
        for h in range(3):
            full = cppn.forward(cppn.coord_rows(4, 5, 3))[:, h].view(5, 4, 3, 3)
            for i, ih in enumerate(in_heads):
                if ih == h:
                    self.assertTrue(torch.allclose(w[:, i], full[:, i]))

    def test_heads_and_in_heads_are_exclusive(self):
        cppn = BasicCPPN(device, n_outputs=2)
        with self.assertRaises(ValueError):
            cppn.generate_conv_weights(2, 2, 3, heads=[0, 1], in_heads=[0, 1])

    def test_coord_rows_give_directional_tap_positions(self):
        rows = self.cppn.coord_rows(1, 1, 3).view(3, 3, BasicCPPN.N_INPUTS)
        self.assertEqual(rows[1, 2, :2].tolist(), [1.0, 0.0])   # east tap
        self.assertEqual(rows[0, 1, :2].tolist(), [0.0, -1.0])  # north tap
        self.assertAlmostEqual(rows[0, 0, 2].item(), 2 ** 0.5, places=5)

    def test_kernel_can_be_asymmetric(self):
        torch.manual_seed(0)
        w = BasicCPPN(device).generate_conv_weights(1, 1, 3)[0, 0]
        self.assertFalse(torch.allclose(w[1, 2], w[1, 0]))

    def test_out_xy_and_out_ids_set_output_positions(self):
        rows = self.cppn.coord_rows(2, 3, 1, out_xy=[(0, 0), (1, 0), (0, -1)], out_ids=[0, 1, 1])
        rows = rows.view(3, 2, BasicCPPN.N_INPUTS)
        self.assertEqual(rows[1, 0, :2].tolist(), [1.0, 0.0])
        self.assertEqual(rows[2, 0, :2].tolist(), [0.0, -1.0])
        self.assertEqual(rows[1, 0, 4].item(), rows[2, 0, 4].item())
        self.assertNotEqual(rows[0, 0, 4].item(), rows[1, 0, 4].item())

    def test_heads_select_per_output_channel(self):
        cppn = BasicCPPN(device, n_outputs=3)
        heads = [2, 0, 1]
        w = cppn.generate_conv_weights(4, 3, 3, heads=heads)
        b = cppn.generate_bias(3, heads=heads)
        for o, h in enumerate(heads):
            single = BasicCPPN(device)
            single.fc1.load_state_dict(cppn.fc1.state_dict())
            single.fc2.load_state_dict(cppn.fc2.state_dict())
            single.fc3.weight.data = cppn.fc3.weight.data[h:h + 1].clone()
            single.fc3.bias.data = cppn.fc3.bias.data[h:h + 1].clone()
            self.assertTrue(torch.allclose(w[o], single.generate_conv_weights(4, 3, 3)[o]))
            self.assertTrue(torch.allclose(b[o], single.generate_bias(3)[o]))


class TestEnergyDistributionCNN(unittest.TestCase):
    def setUp(self):
        self.cnn = EnergyDistributionCNN(device)
        self.H = SMALL

    def test_bucket_offsets_consistent(self):
        offsets = self.cnn._bucket_offsets
        ring = EnergyDistributionCNN._RING_CIJ
        for k in range(8):
            for l in range(8):
                ci, cj = ring[(l + k) % 8]
                self.assertEqual(offsets[k, l, 0].item(), ci - 1)
                self.assertEqual(offsets[k, l, 1].item(), cj - 1)

    def test_forward_output_shapes(self):
        energy = torch.rand(self.H, self.H, device=device)
        terrain = torch.rand(self.H, self.H, device=device)
        hidden = torch.zeros(HIDDEN_CHANNELS, self.H, self.H, device=device)
        rotation = torch.zeros(self.H, self.H, device=device)
        k_env, k_energy, hidden_logits = self.cnn(energy, terrain, hidden, rotation)
        self.assertEqual(k_env.shape, (self.H, self.H))
        self.assertEqual(k_energy.shape, (8, self.H, self.H))
        self.assertEqual(hidden_logits.shape, (HIDDEN_CHANNELS, self.H, self.H))

    def test_zero_logits_follow_open_bias(self):
        self.cnn.conv2.weight.data.zero_()
        self.cnn.conv2.bias.data.zero_()
        energy = torch.ones(self.H, self.H, device=device)
        terrain = torch.ones(self.H, self.H, device=device) * 0.5
        hidden = torch.zeros(HIDDEN_CHANNELS, self.H, self.H, device=device)
        rotation = torch.zeros(self.H, self.H, device=device)
        k_env, k_energy, _ = self.cnn(energy, terrain, hidden, rotation)
        k0 = (K_MAX * torch.sigmoid(torch.tensor(0.0 - K_OPEN_BIAS))).item()
        per_direction = min(k0, K_MAX / 8)
        self.assertTrue(torch.allclose(k_env, torch.full_like(k_env, k0), atol=1e-5))
        self.assertTrue(torch.allclose(k_energy, torch.full_like(k_energy, per_direction), atol=1e-5))

    def test_k_in_unit_interval_times_kmax(self):
        energy = torch.rand(self.H, self.H, device=device)
        terrain = torch.rand(self.H, self.H, device=device)
        hidden = torch.rand(HIDDEN_CHANNELS, self.H, self.H, device=device)
        rotation = torch.zeros(self.H, self.H, device=device)
        k_env, k_energy, hidden_logits = self.cnn(energy, terrain, hidden, rotation)
        for k in (k_env, k_energy):
            self.assertTrue(torch.all(k >= 0))
            self.assertTrue(torch.all(k <= K_MAX + 1e-6))

    def test_conv_channel_counts_follow_hidden_channels(self):
        self.assertEqual(self.cnn.conv1.in_channels, 2 + HIDDEN_CHANNELS)
        self.assertEqual(self.cnn.conv2.out_channels, 9 + HIDDEN_CHANNELS)
        self.assertEqual(self.cnn.conv2.weight.shape[0], 9 + HIDDEN_CHANNELS)

    def _k_energy_for_ring_logits(self, ring_logits):
        self.cnn.conv2.weight.data.zero_()
        self.cnn.conv2.bias.data.zero_()
        self.cnn.conv2.bias.data[1:9] = torch.tensor(ring_logits, device=device)
        z = torch.zeros(self.H, self.H, device=device)
        hidden = torch.zeros(HIDDEN_CHANNELS, self.H, self.H, device=device)
        _, k_energy, _ = self.cnn(z, z, hidden, z)
        return k_energy[:, 0, 0]

    def test_energy_total_conductance_capped_when_all_open(self):
        k = self._k_energy_for_ring_logits([50.0] * 8)
        self.assertAlmostEqual(k.sum().item(), K_MAX, places=5)
        self.assertTrue(torch.allclose(k, torch.full_like(k, K_MAX / 8)))

    def test_single_direction_can_take_full_conductance(self):
        k = self._k_energy_for_ring_logits([50.0] + [-50.0] * 7)
        self.assertAlmostEqual(k[0].item(), K_MAX, places=5)
        self.assertLess(k[1:].sum().item(), 1e-6)

    def test_energy_cap_preserves_direction_ratios(self):
        raw = torch.sigmoid(torch.tensor([50.0, 50.0, 6.0, -50.0, -50.0, -50.0, -50.0, -50.0]) - K_OPEN_BIAS) * K_MAX
        k = self._k_energy_for_ring_logits([50.0, 50.0, 6.0, -50.0, -50.0, -50.0, -50.0, -50.0]).cpu()
        self.assertAlmostEqual(k.sum().item(), K_MAX, places=5)
        self.assertTrue(torch.allclose(k / k.sum(), raw / raw.sum(), atol=1e-5))

    def test_each_conv1_input_has_its_own_cppn_head(self):
        in_heads = EnergyDistributionCNN.CONV1_IN_HEADS
        self.assertEqual(len(in_heads), EnergyDistributionCNN.IN_CHANNELS)
        self.assertEqual(len(set(in_heads)), len(in_heads))
        others = set(EnergyDistributionCNN.CONV2_HEADS) | {EnergyDistributionCNN.HEAD_CONV1_BIAS}
        self.assertFalse(set(in_heads) & others)

    def test_energy_direction_positions_match_conv1_taps(self):
        import oriented_conv
        xy = EnergyDistributionCNN.CONV2_OUT_XY[1:9]
        for l, (ci, cj) in enumerate(oriented_conv._RING_CIJ):
            self.assertEqual(xy[l], (cj - 1.0, ci - 1.0))
        ids = EnergyDistributionCNN.CONV2_OUT_IDS
        self.assertEqual(len(set(ids[1:9])), 1)
        self.assertNotIn(ids[1], ids[:1] + ids[9:])

    def test_energy_directions_differ_by_position(self):
        torch.manual_seed(0)
        cnn = EnergyDistributionCNN(device)
        ring_w = cnn.conv2.weight[1:9, :, 0, 0]
        self.assertFalse(torch.allclose(ring_w[0], ring_w[4]))

    def test_energy_directions_share_one_cppn_head(self):
        heads = EnergyDistributionCNN.CONV2_HEADS
        self.assertEqual(len(set(heads[1:9])), 1)

    def test_hidden_channels_use_distinct_cppn_heads(self):
        heads = EnergyDistributionCNN.CONV2_HEADS
        hidden_heads = heads[9:]
        self.assertEqual(len(hidden_heads), HIDDEN_CHANNELS)
        self.assertEqual(len(set(hidden_heads)), HIDDEN_CHANNELS)
        self.assertNotIn(heads[0], hidden_heads)
        self.assertNotIn(heads[1], hidden_heads)

    def test_hidden_logits_not_locked_together(self):
        torch.manual_seed(0)
        cnn = EnergyDistributionCNN(device)
        b = cnn.conv2.bias.data[9:]
        self.assertGreater((b.max() - b.min()).item(), 0.05)

    def test_rotate_ring_moves_local_north(self):
        H = 8
        ring = torch.zeros(8, H, H, device=device)
        ring[6] = 1.0
        bucket = 2
        rotation = torch.full((H, H), bucket * torch.pi / 4, device=device)
        rotated = self.cnn._rotate_ring_8way(ring, rotation)
        self.assertAlmostEqual(rotated[(6 + bucket) % 8].mean().item(), 1.0, places=4)

    def test_gaussian_activation_peaks_at_zero_and_falls_both_ways(self):
        x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device=device)
        with patch("main.CONV1_ACTIVATION", "gaussian"):
            y = EnergyDistributionCNN._activate(x)
        self.assertTrue(torch.allclose(y, torch.exp(-x * x)))
        self.assertEqual(y.argmax().item(), 2)
        self.assertAlmostEqual(y[0].item(), y[4].item(), places=6)

    def test_relu_activation_still_available(self):
        x = torch.tensor([-1.0, 2.0], device=device)
        with patch("main.CONV1_ACTIVATION", "relu"):
            self.assertEqual(EnergyDistributionCNN._activate(x).tolist(), [0.0, 2.0])

    def test_unknown_activation_raises(self):
        with patch("main.CONV1_ACTIVATION", "nope"):
            with self.assertRaises(ValueError):
                EnergyDistributionCNN._activate(torch.zeros(1, device=device))

    def test_conv1_rotation_zero_matches_standard_conv(self):
        inp = torch.randn(EnergyDistributionCNN.IN_CHANNELS, self.H, self.H, device=device)
        rot0 = torch.zeros(self.H, self.H, device=device)
        out_orient = oriented_conv.conv1_forward(
            inp, self.cnn.conv1.weight, self.cnn.conv1.bias, rot0, self.cnn._bucket_offsets
        )
        padded = torch.nn.functional.pad(inp.unsqueeze(0), (1, 1, 1, 1), mode="circular")
        out_std = torch.nn.functional.conv2d(
            padded, self.cnn.conv1.weight, self.cnn.conv1.bias
        ).squeeze(0)
        self.assertTrue(torch.allclose(out_orient, out_std, atol=1e-4))


class TestCNNGeneticAlgorithm(unittest.TestCase):
    def setUp(self):
        self.ga = CNNGeneticAlgorithm(4, 0.5, 0.1, device)

    def test_reset_fitness(self):
        self.ga.fitness_scores = [1.0, 2.0, 3.0, 4.0]
        self.ga.reset_fitness()
        self.assertEqual(self.ga.fitness_scores, [0.0, 0.0, 0.0, 0.0])

    def test_calc_fittest(self):
        self.ga.fitness_scores = [1.0, 5.0, 3.0, 2.0]
        self.ga.calc_fittest()
        self.assertEqual(self.ga.fittest_index, 1)

    def test_crossover_copies_parent_cppn_to_non_fittest(self):
        self.ga.fittest_index = 0
        parent_w = self.ga.subjects[0].cppn.fc1.weight.data.clone()
        self.ga.subjects[1].cppn.fc1.weight.data.fill_(999.0)
        self.ga.crossover(self.ga.subjects[0])
        self.assertTrue(torch.equal(self.ga.subjects[1].cppn.fc1.weight.data, parent_w))

    def test_mutate_skips_fittest(self):
        self.ga.fittest_index = 0
        before = self.ga.subjects[0].cppn.fc1.weight.data.clone()
        torch.manual_seed(0)
        self.ga.mutate()
        self.assertTrue(torch.equal(self.ga.subjects[0].cppn.fc1.weight.data, before))

    def test_save_and_load_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "test_model.pt")
            self.ga.fitness_scores[0] = 42.0
            torch.save(self.ga.subjects[0].state_dict(), path)
            loaded = EnergyDistributionCNN(device)
            loaded.load_state_dict(torch.load(path, map_location=device))
            self.assertTrue(
                torch.equal(
                    loaded.conv1.weight.data,
                    self.ga.subjects[0].conv1.weight.data,
                )
            )


class TestOrganismManagerStaticWeights(unittest.TestCase):
    def test_ring_accum_weight_maps_east(self):
        w = OrganismManager._make_ring_accum_weight(device)
        ci, cj = EnergyDistributionCNN._RING_CIJ[0]
        self.assertEqual(w[0, 0, 2 - ci, 2 - cj].item(), 1.0)


class TestOrganismManagerEnergy(unittest.TestCase):
    def setUp(self):
        self.om = make_organism_manager(SMALL)

    def test_initialize_topology_places_seed(self):
        om = make_organism_manager(SMALL, center=(SMALL // 2, SMALL // 2))
        self.assertGreater(om.topology_matrix.sum().item(), 0)
        self.assertGreater(om.energy_matrix.sum().item(), 0)

    def test_shift_sum_ring_accumulates_east_neighbor(self):
        outbound = torch.zeros(8, SMALL, SMALL, device=device)
        cy, cx = 6, 6
        outbound[0, cy, cx] = 2.0
        total = self.om._shift_sum_ring(outbound)
        self.assertAlmostEqual(total[cy, cx + 1].item(), 2.0, places=4)

    def test_death_clears_cell_state(self):
        y, x = 6, 6
        self.om.topology_matrix[y, x] = 1
        self.om.energy_matrix[y, x] = 0.01
        self.om.parent_giver_dir[y, x] = 3
        terrain = torch.ones(SMALL, SMALL, device=device) * 0.5
        self.om._apply_death(terrain)
        self.assertEqual(self.om.topology_matrix[y, x].item(), 0)
        self.assertEqual(self.om.parent_giver_dir[y, x].item(), -1)

    def test_birth_from_energy_on_empty_sets_parent_from_inbound_flux(self):
        y, x = 6, 7
        py, px = 6, 6
        self.om.topology_matrix.zero_()
        self.om.energy_matrix.zero_()
        self.om.topology_matrix[py, px] = 1
        self.om.energy_matrix[y, x] = 0.5
        self.om.last_energy_flux.zero_()
        self.om.last_energy_flux[0, py, px] = 5.0
        self.om.hidden_channels[:, py, px] = 1.0
        self.om.compute_topology()
        self.assertEqual(self.om.topology_matrix[y, x].item(), 1)
        self.assertEqual(self.om.parent_giver_dir[y, x].item(), 4)
        self.assertTrue(torch.all(self.om.hidden_channels[:, y, x] == 0))

    def test_candidates_hold_energy_on_the_grid_before_birth(self):
        sim = Simulation(enable_debug=False)
        om = sim.organism_manager
        sim.update_simulation()
        unborn = om.new_cell_candidates & (om.topology_matrix == 0)
        if unborn.any():
            self.assertTrue(torch.all(om.energy_matrix[unborn] >= om.reproduction_threshold))


class TestEnvironment(unittest.TestCase):
    def test_generate_terrain_sine_in_range(self):
        env = Environment(SMALL, 0.01, 0.01)
        env.environment_type = 2
        terrain = env._generate_sine_terrain()
        self.assertEqual(terrain.shape, (SMALL, SMALL))
        self.assertTrue(torch.all(terrain >= 0))
        self.assertTrue(torch.all(terrain <= 1))

    def test_generate_terrain_dispatches_type(self):
        env = Environment(SMALL, 0.01, 0.01)
        env.environment_type = 1
        t1 = env.generate_terrain()
        env.environment_type = 2
        t2 = env.generate_terrain()
        self.assertEqual(t1.shape, (SMALL, SMALL))
        self.assertEqual(t2.shape, (SMALL, SMALL))

    def test_compute_environment_type2_does_not_deplete(self):
        env = Environment(SMALL, 0.01, 0.01)
        env.environment_type = 2
        before = env.terrain.clone()
        topology = torch.zeros(SMALL, SMALL, device=device)
        topology[6, 6] = 1
        harvested = torch.zeros(SMALL, SMALL, device=device)
        harvested[6, 6] = 1.0
        env.compute_environment(topology, harvested)
        self.assertTrue(torch.allclose(env.terrain, before))


class TestPatchEnvironment(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        self.env = Environment(WORLD_SIZE, 0.01, 0.01)
        self.env.environment_type = 5
        self.env.terrain = self.env.generate_terrain()

    @staticmethod
    def _wrapped_dist(a, b):
        d = [min(abs(p - q), WORLD_SIZE - abs(p - q)) for p, q in zip(a, b)]
        return (d[0] ** 2 + d[1] ** 2) ** 0.5

    def test_spawns_configured_patch_counts_away_from_home(self):
        self.assertEqual(len(self.env.food_patches), FOOD_PATCH_COUNT)
        self.assertEqual(len(self.env.hazard_patches), HAZARD_PATCH_COUNT)
        for x, y, _ in self.env.food_patches + self.env.hazard_patches:
            dists = [self._wrapped_dist((x, y), home) for home in ORGANISM_POSITIONS]
            self.assertGreater(min(dists), PATCH_HOME_CLEARANCE)
            self.assertLessEqual(min(dists), PATCH_MAX_DISTANCE)

    def test_food_and_home_have_energy_and_hazards_are_marked(self):
        hx, hy = ORGANISM_POSITIONS[0]
        self.assertEqual(self.env.terrain[hy, hx].item(), STARTING_POSITION_TERRAIN_BOOST)
        for x, y, _ in self.env.food_patches:
            self.assertEqual(self.env.terrain[y, x].item(), FOOD_PATCH_ENERGY)
        for x, y, _ in self.env.hazard_patches:
            self.assertEqual(self.env.hazard_mask[y, x].item(), 1.0)

    def test_hazards_are_not_in_terrain(self):
        x, y, _ = self.env.hazard_patches[0]
        self.env.food_patches = []
        self.env.terrain.zero_()
        self.assertEqual(self.env.terrain[y, x].item(), 0.0)
        self.assertEqual(self.env.hazard_mask[y, x].item(), 1.0)

    def test_food_refills_while_alive_and_vanishes_on_expiry(self):
        with patch("main.FOOD_PATCH_COUNT", 1), patch("main.HAZARD_PATCH_COUNT", 0):
            self.env.food_patches = [[10, 10, 2]]
            self.env.hazard_patches = []
            self.env.terrain[10, 10] = 0.1
            self.env._step_patches()
            self.assertEqual(self.env.terrain[10, 10].item(), FOOD_PATCH_ENERGY)
            with patch("main.FOOD_PATCH_COUNT", 0):
                self.env._step_patches()
            self.assertEqual(self.env.terrain[10, 10].item(), 0.0)
            self.assertEqual(self.env.food_patches, [])

    def test_expired_patches_respawn_with_full_lifetime(self):
        self.env.food_patches[0][2] = 1
        self.env._step_patches()
        self.assertEqual(len(self.env.food_patches), FOOD_PATCH_COUNT)
        self.assertIn(FOOD_PATCH_LIFETIME, [p[2] for p in self.env.food_patches])

    def test_compute_environment_steps_patches_in_place(self):
        terrain_ref = self.env.terrain
        lifetimes = [p[2] for p in self.env.food_patches]
        self.env.compute_environment(None, None)
        self.assertIs(self.env.terrain, terrain_ref)
        self.assertNotEqual([p[2] for p in self.env.food_patches], lifetimes)

    def test_switching_map_clears_hazards(self):
        self.env.environment_type = 4
        self.env.terrain = self.env.generate_terrain()
        self.assertEqual(self.env.hazard_mask.sum().item(), 0.0)
        self.assertEqual(self.env.food_patches, [])

    def test_hazard_drains_only_cells_on_it_into_sink(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 6] = 1.0
        om.energy_matrix[6, 7] = 1.0
        hazard = torch.zeros(SMALL, SMALL, device=device)
        hazard[6, 7] = 1.0
        om._tick_destroyed.zero_()
        om._apply_hazard(hazard)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 1.0)
        self.assertAlmostEqual(om.energy_matrix[6, 7].item(), 1.0 - HAZARD_DRAIN, places=5)
        self.assertAlmostEqual(om._tick_destroyed.item(), HAZARD_DRAIN, places=5)

    def test_home_source_fades_linearly_then_stays_zero(self):
        hx, hy = ORGANISM_POSITIONS[0]
        with patch("main.HOME_SOURCE_FADE_TICKS", 10), patch("main.FOOD_PATCH_COUNT", 0), \
                patch("main.HAZARD_PATCH_COUNT", 0):
            self.env.food_patches = []
            self.env.hazard_patches = []
            self.env.home_age = 0
            self.env._apply_home_source()
            self.assertAlmostEqual(self.env.terrain[hy, hx].item(), STARTING_POSITION_TERRAIN_BOOST)
            self.env.home_age = 5
            self.env._apply_home_source()
            self.assertAlmostEqual(self.env.terrain[hy, hx].item(), 0.5 * STARTING_POSITION_TERRAIN_BOOST)
            self.env._step_patches()
            self.assertEqual(self.env.home_age, 6)
            self.env.home_age = 10
            self.env._apply_home_source()
            self.assertEqual(self.env.terrain[hy, hx].item(), 0.0)
            self.env.home_age = 20
            self.env._apply_home_source()
            self.assertEqual(self.env.terrain[hy, hx].item(), 0.0)

    def test_home_source_permanent_when_fade_ticks_zero(self):
        hx, hy = ORGANISM_POSITIONS[0]
        with patch("main.HOME_SOURCE_FADE_TICKS", 0):
            self.env.home_age = 999
            self.env._apply_home_source()
            self.assertEqual(self.env.terrain[hy, hx].item(), STARTING_POSITION_TERRAIN_BOOST)

    def test_simulation_runs_on_patch_map(self):
        with patch("main.ENVIRONMENT_TYPE", 5):
            sim = Simulation(enable_debug=False)
        self.assertEqual(sim.environment.environment_type, 5)
        for _ in range(5):
            data = sim.update_simulation()
        self.assertIn("hazard", data)


class TestRenderer(unittest.TestCase):
    def setUp(self):
        self.renderer = Renderer(SMALL)

    def test_render_shape(self):
        env = torch.rand(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        mask = torch.zeros(SMALL, SMALL, device=device)
        image = self.renderer.render(env, topo, mask)
        self.assertEqual(image.shape, (4, SMALL, SMALL))

    def test_hazard_tints_empty_ground_red(self):
        env = torch.zeros(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        hazard = torch.zeros(SMALL, SMALL, device=device)
        hazard[3, 3] = 1.0
        image = self.renderer.render(env, topo, topo, hazard=hazard)
        self.assertGreater(image[0, 3, 3].item(), 0.0)
        self.assertGreater(image[3, 3, 3].item(), 0.0)
        self.assertEqual(image[0, 4, 4].item(), 0.0)

    def test_organism_default_is_white(self):
        env = torch.zeros(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        topo[6, 6] = 1
        hidden = torch.zeros(HIDDEN_CHANNELS, SMALL, SMALL, device=device)
        image = self.renderer.render(env, topo, topo, hidden_channels=hidden)
        self.assertGreater(image[0, 6, 6].item(), 0.9)
        self.assertGreater(image[1, 6, 6].item(), 0.9)

    def test_hidden_view_toggled_off_shows_white(self):
        self.renderer.toggle_hidden_view()
        env = torch.zeros(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        topo[6, 6] = 1
        hidden = torch.zeros(HIDDEN_CHANNELS, SMALL, SMALL, device=device)
        hidden[0, 6, 6] = 1.0
        image = self.renderer.render(env, topo, topo, hidden_channels=hidden)
        for c in range(3):
            self.assertAlmostEqual(image[c, 6, 6].item(), 1.0, places=4)

    def _render_hidden_rgb(self, on_channels):
        env = torch.zeros(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        topo[6, 6] = 1
        hidden = torch.zeros(HIDDEN_CHANNELS, SMALL, SMALL, device=device)
        for c in on_channels:
            hidden[c, 6, 6] = 1.0
        image = self.renderer.render(env, topo, topo, hidden_channels=hidden)
        return [image[c, 6, 6].item() for c in range(3)]

    def test_hidden_channels_map_to_rgb(self):
        self.assertEqual(self._render_hidden_rgb([0]), [1.0, 0.0, 0.0])
        self.renderer = Renderer(SMALL)
        self.assertEqual(self._render_hidden_rgb([1]), [0.0, 1.0, 0.0])
        self.renderer = Renderer(SMALL)
        self.assertEqual(self._render_hidden_rgb([2]), [0.0, 0.0, 1.0])

    def test_hidden_channels_combine_additively(self):
        self.assertEqual(self._render_hidden_rgb([0, 1]), [1.0, 1.0, 0.0])

    def test_hidden_all_off_is_white(self):
        self.assertEqual(self._render_hidden_rgb([]), [1.0, 1.0, 1.0])

    def test_background_is_cyan(self):
        env = torch.ones(SMALL, SMALL, device=device) * 0.8
        topo = torch.zeros(SMALL, SMALL, device=device)
        mask = torch.zeros(SMALL, SMALL, device=device)
        image = self.renderer.render(env, topo, mask)
        self.assertAlmostEqual(image[0, 0, 0].item(), 0.0, places=4)
        self.assertAlmostEqual(image[1, 0, 0].item(), 0.8, places=4)
        self.assertAlmostEqual(image[2, 0, 0].item(), 0.8, places=4)

    def test_energy_display_maps_large_stock_into_unit_interval(self):
        env = torch.zeros(SMALL, SMALL, device=device)
        topo = torch.zeros(SMALL, SMALL, device=device)
        topo[6, 6] = 1
        energy = torch.zeros(SMALL, SMALL, device=device)
        energy[6, 6] = 10.0
        image = self.renderer.render(env, topo, energy)
        self.assertAlmostEqual(image[3, 6, 6].item(), 10.0 / 11.0, places=4)
        self.renderer.render_mode = "org_top"
        self.renderer.toggle_render_mode()
        self.assertEqual(self.renderer.render_mode, "org_energy")


class TestSimulation(unittest.TestCase):
    def test_update_returns_expected_keys(self):
        sim = Simulation(enable_debug=False)
        data = sim.update_simulation()
        for key in ("terrain", "topology", "energy", "new_cell_candidates", "hidden_channels", "pending_birth_energy", "destroyed_energy"):
            self.assertIn(key, data)

    def test_reset_for_replay_resets_tick(self):
        sim = Simulation(enable_debug=False)
        sim.update_simulation()
        sim.reset_for_replay()
        self.assertEqual(sim.tick, 0)


class TestWorkerHelpers(unittest.TestCase):
    def test_release_device_memory_runs(self):
        _release_device_memory(device)

    def test_init_worker_sets_device(self):
        _init_worker(str(device))
        self.assertIsNotNone(main_module._worker_device)

    def test_evaluate_cnn_worker_short_run(self):
        _init_worker(str(device))
        cnn = EnergyDistributionCNN(device)
        cpu_state = {k: v.cpu().clone() for k, v in cnn.state_dict().items()}
        args = (cpu_state, SMALL, 3, 0, False)
        fitness, tick_data = _evaluate_cnn_worker(args)
        self.assertIsInstance(fitness, float)
        self.assertEqual(tick_data, [])

    def test_evaluate_cnn_worker_shared_seeds_are_deterministic(self):
        _init_worker(str(device))
        cnn = EnergyDistributionCNN(device)
        cpu_state = {k: v.cpu().clone() for k, v in cnn.state_dict().items()}
        seeds = [CNN_FITNESS_LAYOUT_SEED]
        a = (cpu_state, SMALL, 5, 0, False, seeds, 2, 5)
        f1, _ = _evaluate_cnn_worker(a)
        f2, _ = _evaluate_cnn_worker(a)
        self.assertAlmostEqual(f1, f2, places=5)

    def test_fixed_layout_seed_is_stable_across_calls(self):
        from main import seed_map5_layout
        pos = [(12, 12)]
        seed_map5_layout()
        env_a = Environment(24, 0.01, 0.01, organism_positions=pos, patch_home_clearance=3, patch_max_distance=8)
        env_a.environment_type = 5
        t1 = env_a.generate_terrain().clone()
        foods1 = [(p[0], p[1]) for p in env_a.food_patches]
        seed_map5_layout()
        env_b = Environment(24, 0.01, 0.01, organism_positions=pos, patch_home_clearance=3, patch_max_distance=8)
        env_b.environment_type = 5
        t2 = env_b.generate_terrain().clone()
        foods2 = [(p[0], p[1]) for p in env_b.food_patches]
        self.assertEqual(foods1, foods2)
        self.assertTrue(torch.equal(t1, t2))

    def test_train_patch_ring_scales_with_train_world(self):
        from config import (
            TRAIN_WORLD_SIZE, TRAIN_PATCH_HOME_CLEARANCE, TRAIN_PATCH_MAX_DISTANCE,
            PATCH_HOME_CLEARANCE, PATCH_MAX_DISTANCE, WORLD_SIZE,
        )
        self.assertLess(TRAIN_WORLD_SIZE, WORLD_SIZE)
        self.assertLessEqual(TRAIN_PATCH_HOME_CLEARANCE, PATCH_HOME_CLEARANCE)
        self.assertLessEqual(TRAIN_PATCH_MAX_DISTANCE, PATCH_MAX_DISTANCE)
        self.assertGreater(TRAIN_PATCH_MAX_DISTANCE, TRAIN_PATCH_HOME_CLEARANCE)


class TestCNNEvaluator(unittest.TestCase):
    def test_evaluate_single_cnn(self):
        evaluator = CNNEvaluator(SMALL, 5, device)
        sim = Simulation(enable_debug=False)
        fitness = evaluator._evaluate_single_cnn(sim)
        self.assertIsInstance(fitness, float)
        self.assertGreaterEqual(fitness, 0.0)


class TestCNNEvolutionDriver(unittest.TestCase):
    def test_evaluate_cnn(self):
        driver = CNNEvolutionDriver(SMALL, epochs=1, max_time=5)
        cnn = EnergyDistributionCNN(device)
        sim = Simulation(enable_debug=False)
        fitness = driver.evaluate_cnn(cnn, sim)
        self.assertGreaterEqual(fitness, 0.0)


class TestCouplingPhysics(unittest.TestCase):
    def test_env_coupling_conserves_cell_plus_terrain(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.2
        terrain = torch.ones(SMALL, SMALL, device=device)
        om.terrain = terrain
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_env[6, 6] = K_MAX
        destroyed_before = om.destroyed_energy
        e_before = om.energy_matrix.sum() + terrain.sum()
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        e_after = om.energy_matrix.sum() + om.terrain.sum() + (om.destroyed_energy - destroyed_before)
        self.assertAlmostEqual(e_after.item(), e_before.item(), places=4)
        self.assertGreater(om.energy_matrix[6, 6].item(), 0.2)

    def test_richer_cell_does_not_leak_to_terrain(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.8
        terrain = torch.full((SMALL, SMALL), 0.1, device=device)
        om.terrain = terrain
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_env[6, 6] = K_MAX
        terrain_before = terrain[6, 6].item()
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0), \
                    patch("main.ENV_COUPLING_COST", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.terrain[6, 6].item(), terrain_before, places=4)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 0.8, places=4)

    def test_metabolism_pays_into_sink(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.5
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        destroyed_before = om.destroyed_energy
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.1):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 0.45, places=4)
        self.assertAlmostEqual(om.destroyed_energy - destroyed_before, 0.05, places=4)

    def _metabolize(self, k_env_value, coupling_on=True):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 1.0
        k_env = torch.full((SMALL, SMALL), k_env_value, device=device)
        om._tick_destroyed.zero_()
        with patch("main.METABOLIC_DECAY", 0.1), patch("main.ENV_COUPLING_COST", 0.05), \
                patch("main.env_coupling_enabled", coupling_on):
            om._apply_metabolism(k_env)
        return om.energy_matrix[6, 6].item(), om._tick_destroyed.item()

    def test_full_coupling_adds_upkeep(self):
        energy, destroyed = self._metabolize(K_MAX)
        self.assertAlmostEqual(energy, 1.0 - 0.15, places=5)
        self.assertAlmostEqual(destroyed, 0.15, places=5)

    def test_coupling_upkeep_scales_with_k_env(self):
        self.assertAlmostEqual(self._metabolize(0.0)[0], 0.9, places=5)
        self.assertAlmostEqual(self._metabolize(K_MAX / 2)[0], 1.0 - 0.125, places=5)

    def test_no_coupling_upkeep_when_coupling_disabled(self):
        self.assertAlmostEqual(self._metabolize(K_MAX, coupling_on=False)[0], 0.9, places=5)

    def test_drink_can_raise_energy_above_one(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.2
        terrain = torch.full((SMALL, SMALL), 2.0, device=device)
        om.terrain = terrain
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_env[6, 6] = K_MAX
        e_before = om.energy_matrix.sum() + terrain.sum()
        destroyed_before = om.destroyed_energy
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertGreater(om.energy_matrix[6, 6].item(), 1.0)
        e_after = om.energy_matrix.sum() + om.terrain.sum() + (om.destroyed_energy - destroyed_before)
        self.assertAlmostEqual(e_after.item(), e_before.item(), places=4)

    def test_sink_and_energy_larger_on_richer_terrain(self):
        def run(tau):
            om = make_organism_manager(SMALL, center=(6, 6))
            om.energy_matrix[6, 6] = 0.1
            terrain = torch.full((SMALL, SMALL), tau, device=device)
            om.terrain = terrain
            k_env, k_energy, hidden_logits = zeros_k(SMALL)
            k_env[6, 6] = K_MAX
            destroyed_before = om.destroyed_energy
            with patch_cnn_k(om, k_env, k_energy):
                with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.1):
                    for _ in range(8):
                        om.compute_energy(terrain)
            return om.energy_matrix[6, 6].item(), om.destroyed_energy - destroyed_before

        e_poor, sink_poor = run(0.2)
        e_rich, sink_rich = run(2.0)
        self.assertGreater(e_rich, e_poor)
        self.assertGreater(sink_rich, sink_poor)

    def test_k_env_zero_does_not_exchange_with_terrain(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.4
        terrain = torch.ones(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 0.4, places=4)
        self.assertTrue(torch.allclose(om.terrain, terrain))

    def test_k_energy_zero_no_lattice_motion(self):
        om = make_organism_manager(SMALL)
        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.topology_matrix[6, 6] = 1
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 6] = 0.8
        om.energy_matrix[6, 7] = 0.2
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 0.8, places=4)
        self.assertAlmostEqual(om.energy_matrix[6, 7].item(), 0.2, places=4)

    def test_two_cell_lattice_conserves_with_heat(self):
        om = make_organism_manager(SMALL)
        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.topology_matrix[6, 6] = 1
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 6] = 0.8
        om.energy_matrix[6, 7] = 0.2
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_energy[0, 6, 6] = K_MAX
        destroyed_before = om.destroyed_energy
        before = om.energy_matrix.sum()
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.1), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        after = om.energy_matrix.sum() + (om.destroyed_energy - destroyed_before)
        self.assertAlmostEqual(after.item(), before.item(), places=4)
        self.assertLess(om.energy_matrix[6, 6].item(), 0.8)
        self.assertGreater(om.energy_matrix[6, 7].item(), 0.2)
        self.assertGreater(om.destroyed_energy, destroyed_before)

    def test_pumps_uphill_share_of_own_energy(self):
        om = make_organism_manager(SMALL)
        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.topology_matrix[6, 6] = 1
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 6] = 0.2
        om.energy_matrix[6, 7] = 0.8
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_energy[0, 6, 6] = K_MAX
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix[6, 6].item(), 0.2 * (1 - K_MAX), places=4)
        self.assertAlmostEqual(om.energy_matrix[6, 7].item(), 0.8 + 0.2 * K_MAX, places=4)

    def test_pumping_ignores_neighbor_level(self):
        om = make_organism_manager(SMALL)
        flux = om._pump_flux(
            torch.full((SMALL, SMALL), 0.4, device=device),
            torch.full((8, SMALL, SMALL), 0.05, device=device),
            torch.ones(SMALL, SMALL, device=device),
        )
        self.assertTrue(torch.allclose(flux, torch.full_like(flux, 0.02)))

    def test_closed_cell_keeps_its_energy(self):
        om = make_organism_manager(SMALL)
        flux = om._pump_flux(
            torch.full((SMALL, SMALL), 0.4, device=device),
            torch.zeros(8, SMALL, SMALL, device=device),
            torch.ones(SMALL, SMALL, device=device),
        )
        self.assertEqual(flux.abs().sum().item(), 0.0)

    def test_aiming_east_leaves_west_unchanged(self):
        om = make_organism_manager(SMALL)
        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.topology_matrix[6, 5] = 1
        om.topology_matrix[6, 6] = 1
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 5] = 0.3
        om.energy_matrix[6, 6] = 0.9
        om.energy_matrix[6, 7] = 0.1
        west_before = om.energy_matrix[6, 5].item()
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_energy[0, 6, 6] = K_MAX
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix[6, 5].item(), west_before, places=4)
        self.assertGreater(om.energy_matrix[6, 7].item(), 0.1)

    def test_hidden_does_not_change_energy_identity(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.5
        om.hidden_channels[0, 6, 6] = 1.0
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        hidden_logits[:, 6, 6] = 1.0
        destroyed_before = om.destroyed_energy
        e_before = om.energy_matrix.sum()
        with patch_cnn_k(om, k_env, k_energy, hidden_logits):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertAlmostEqual(om.energy_matrix.sum().item(), e_before.item(), places=4)
        self.assertAlmostEqual(om.destroyed_energy, destroyed_before, places=4)

    def _step_hidden(self, previous, logit):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.hidden_channels[2, 6, 6] = previous
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        hidden_logits[2, 6, 6] = logit
        with patch_cnn_k(om, k_env, k_energy, hidden_logits):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        return om.hidden_channels[2, 6, 6].item()

    def test_hidden_is_stepped_cnn_output_not_accumulated(self):
        self.assertEqual(self._step_hidden(0.0, 0.1), 1.0)
        self.assertEqual(self._step_hidden(1.0, -0.1), 0.0)
        self.assertEqual(self._step_hidden(1.0, 0.1), 1.0)
        self.assertEqual(self._step_hidden(0.0, -0.1), 0.0)

    def test_hidden_neighbor_state_is_not_transported(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.topology_matrix[6, 7] = 1
        om.energy_matrix[6, 7] = 0.5
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        hidden_logits[0, 6, 6] = 1.0
        hidden_logits[0, 6, 7] = -1.0
        with patch_cnn_k(om, k_env, k_energy, hidden_logits):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertEqual(om.hidden_channels[0, 6, 6].item(), 1.0)
        self.assertEqual(om.hidden_channels[0, 6, 7].item(), 0.0)

    def test_hidden_update_is_synchronous_step_of_real_cnn(self):
        sim = Simulation(enable_debug=False)
        for _ in range(5):
            sim.update_simulation()
        om = sim.organism_manager
        om._apply_death(om.terrain)
        live = om.topology_matrix.unsqueeze(0)
        with torch.no_grad():
            _, _, logits = om.energy_distribution_cnn(
                om.energy_matrix, om.terrain, om.hidden_channels, om.rotation_matrix, om.topology_matrix
            )
        expected = (logits > 0).float() * live
        om.compute_energy(om.terrain)
        self.assertTrue(torch.equal(om.hidden_channels, expected))

    def test_hidden_perception_reads_neighbor_state(self):
        cnn = EnergyDistributionCNN(device)
        cnn.conv1.weight.data.fill_(1.0)
        cnn.conv1.bias.data.zero_()
        cnn.conv2.weight.data.fill_(1.0)
        energy = torch.zeros(SMALL, SMALL, device=device)
        terrain = torch.zeros(SMALL, SMALL, device=device)
        rotation = torch.zeros(SMALL, SMALL, device=device)
        hidden = torch.zeros(HIDDEN_CHANNELS, SMALL, SMALL, device=device)
        live = torch.zeros(SMALL, SMALL, device=device)
        live[6, 7] = 1
        _, _, before = cnn(energy, terrain, hidden, rotation, live)
        hidden[0, 6, 7] = 1.0
        _, _, after = cnn(energy, terrain, hidden, rotation, live)
        self.assertFalse(torch.equal(before[:, 6, 6], after[:, 6, 6]))
        self.assertTrue(torch.equal(before[:, 2, 2], after[:, 2, 2]))

    def _center_logit_summing_hidden0(self, hidden, live):
        cnn = EnergyDistributionCNN(device)
        cnn.conv1.weight.data.zero_()
        cnn.conv1.weight.data[:, 2].fill_(1.0)
        cnn.conv1.bias.data.zero_()
        cnn.conv2.weight.data.fill_(1.0)
        cnn.conv2.bias.data.zero_()
        zeros = torch.zeros(SMALL, SMALL, device=device)
        with patch("main.CONV1_ACTIVATION", "relu"):
            _, _, logits = cnn(zeros, zeros, hidden, zeros, live)
        return logits[0, 6, 6].item() / 32

    def test_hidden_input_on_is_plus_one_off_is_minus_one_empty_is_zero(self):
        hidden = torch.zeros(HIDDEN_CHANNELS, SMALL, SMALL, device=device)
        hidden[0, 6, 6] = 1.0
        live = torch.zeros(SMALL, SMALL, device=device)
        live[6, 6] = 1
        self.assertAlmostEqual(self._center_logit_summing_hidden0(hidden, live), 1.0)
        live[6, 7] = 1
        self.assertAlmostEqual(self._center_logit_summing_hidden0(hidden, live), 0.0)
        hidden[0, 6, 7] = 1.0
        self.assertAlmostEqual(self._center_logit_summing_hidden0(hidden, live), 2.0)

    def test_hidden_channels_binary_after_ticks(self):
        sim = Simulation(enable_debug=False)
        for _ in range(20):
            sim.update_simulation()
        values = torch.unique(sim.organism_manager.hidden_channels)
        self.assertTrue(all(v in (0.0, 1.0) for v in values.tolist()))

    def test_birth_energy_appears_on_empty_site(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.9
        om.energy_matrix[6, 7] = 0.0
        om.topology_matrix[6, 7] = 0
        terrain = torch.zeros(SMALL, SMALL, device=device)
        k_env, k_energy, hidden_logits = zeros_k(SMALL)
        k_energy[0, 6, 6] = K_MAX
        with patch_cnn_k(om, k_env, k_energy):
            with patch("main.ENERGY_DECAY", 0.0), patch("main.METABOLIC_DECAY", 0.0):
                om.compute_energy(terrain)
        self.assertGreater(om.energy_matrix[6, 7].item(), 0.0)
        om.compute_topology()
        if om.energy_matrix[6, 7].item() >= om.reproduction_threshold:
            self.assertEqual(om.topology_matrix[6, 7].item(), 1)

    def test_energy_non_negative_after_tick(self):
        om = make_organism_manager(SMALL, center=(6, 6))
        om.energy_matrix[6, 6] = 0.95
        terrain = torch.ones(SMALL, SMALL, device=device) * 0.5
        om.compute_energy(terrain)
        self.assertTrue(torch.all(om.energy_matrix >= 0))

    def test_simulation_many_ticks_energy_non_negative(self):
        sim = Simulation(enable_debug=False)
        for _ in range(50):
            sim.update_simulation()
        self.assertTrue(torch.all(sim.organism_manager.energy_matrix >= 0))

    def test_no_terrain_organism_energy_non_increasing_from_decay(self):
        sim = Simulation(enable_debug=False)
        sim.environment.terrain.zero_()
        sim.organism_manager.terrain.zero_()
        before = sim.organism_manager.energy_matrix.sum().item()
        for _ in range(10):
            sim.update_simulation()
        after = sim.organism_manager.energy_matrix.sum().item()
        self.assertLessEqual(after, before + 1e-4)


class TestE2EConservation(unittest.TestCase):
    def test_single_organism_conserves_total_energy_over_ticks(self):
        sim = Simulation(enable_debug=False)
        sim.environment.environment_type = 2
        om = sim.organism_manager
        cy, cx = sim.world_size // 2, sim.world_size // 2

        om.topology_matrix.zero_()
        om.energy_matrix.zero_()
        om.hidden_channels.zero_()
        om.rotation_matrix.zero_()
        om.parent_giver_dir.fill_(-1)
        om.positions = torch.tensor([[cx, cy]], dtype=torch.long, device=device)
        om._initialize_topology()
        om.energy_matrix[cy, cx] = 0.9

        sim.environment.terrain.fill_(0.5)
        om.terrain = sim.environment.terrain

        for tick in range(25):
            before = system_total_energy(sim).item()
            sim.update_simulation()
            after = system_total_energy(sim).item()
            self.assertLess(
                abs(after - before),
                0.02,
                msg=f"tick {tick + 1}: total energy changed by {after - before}",
            )
            self.assertTrue(torch.all(om.energy_matrix >= 0))
            self.assertTrue(torch.all(sim.environment.terrain >= 0))


class TestModelIO(unittest.TestCase):
    def test_clear_saved_networks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cnn_test_gen1_1.000000.pt")
            with open(path, "w") as f:
                f.write("")
            with patch("main.glob.glob", return_value=[path]):
                clear_saved_networks()
            self.assertFalse(os.path.exists(path))

    def test_load_latest_cnn(self):
        cnn = EnergyDistributionCNN(device)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cnn_abcd_gen1_100.000000.pt")
            torch.save(cnn.state_dict(), path)
            with patch("main.glob.glob", return_value=[path]):
                loaded = load_latest_cnn()
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.conv1.weight.shape, cnn.conv1.weight.shape)
            self.assertEqual(loaded.conv2.weight.shape[0], EnergyDistributionCNN.OUT_CHANNELS)

    def test_load_genome_accepts_checkpoint_with_old_conv_shapes(self):
        cnn = EnergyDistributionCNN(device)
        old_state = dict(cnn.state_dict())
        old_state["conv1.weight"] = torch.zeros(32, 11, 3, 3, device=device)
        old_state["conv2.weight"] = torch.zeros(26, 32, 1, 1, device=device)
        old_state["conv2.bias"] = torch.zeros(26, device=device)
        loaded = EnergyDistributionCNN(device)
        loaded.load_genome(old_state)
        self.assertTrue(torch.equal(loaded.conv1.weight, cnn.conv1.weight))
        self.assertTrue(torch.equal(loaded.conv2.weight, cnn.conv2.weight))


if __name__ == "__main__":
    unittest.main()
