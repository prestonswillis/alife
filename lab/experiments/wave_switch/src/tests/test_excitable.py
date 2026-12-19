"""Unit and integration tests for the wave transistor on a learned excitable medium."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import torch

from excitable_ca import (
    ExcitableMediaSimulator,
    HiddenCA,
    InputEncoder,
    OutputDecoder,
    WaveguideRouter,
    checkpoint_id_of_file,
    evaluate_routing,
    fixed_sink,
    fixed_sites,
    gene_code,
    routing_blob_from_model,
    routing_loss,
    balanced_accuracy,
    routing_model_from_blob,
    layout_solvable,
    sample_layouts,
    sample_jittered_layouts,
    curriculum_layout_at,
    torus_manhattan,
    sample_routing_batch,
    train_routing_job,
)


class TestExcitableMedia(unittest.TestCase):
    def test_input_encoder_silent_vs_pulse(self):
        enc = InputEncoder(pulse_radius=1)
        bits = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        pos = torch.tensor([[[10, 12], [20, 22]], [[0, 0], [5, 5]]])
        pulses = enc.encode_batch(bits, pos, grid_size=32)
        self.assertEqual(pulses.shape, (2, 2, 32, 32))
        self.assertEqual(float(pulses[0, 0].sum()), 0.0)
        self.assertEqual(float(pulses[0, 1, 20, 22]), 1.0)
        self.assertEqual(float(pulses[1, 0, 0, 0]), 1.0)
        self.assertEqual(float(pulses[1, 0, 31, 0]), 1.0)  # periodic wrap

    def test_excitable_medium_has_no_trainable_parameters(self):
        media = ExcitableMediaSimulator()
        self.assertEqual(list(media.parameters()), [])

    def test_directional_conductance_steers_wave(self):
        media = ExcitableMediaSimulator()
        H = 24
        u = torch.zeros((1, 1, H, H))
        r = torch.zeros((1, 1, H, H))
        # Held source; high g_L steers potential rightward (cell couples to its left neighbor).
        pulse = InputEncoder(pulse_radius=1).encode_single([1.0], [(12, 12)], H)
        g = torch.zeros((1, 1, 4, H, H))
        g[:, :, 0] = 0.72  # L
        g[:, :, 1] = 0.05  # R
        g[:, :, 2] = 0.05  # U
        g[:, :, 3] = 0.05  # D
        theta = torch.full((1, 1, H, H), 0.35)
        for _ in range(20):
            u, r = media.step_input(u, r, g, theta, pulse=pulse)
        right_mass = float(u[0, 0, :, 15:].sum())
        left_mass = float(u[0, 0, :, :9].sum())
        self.assertGreater(right_mass, left_mass + 0.5)

    def test_leak_damps_the_field(self):
        media = ExcitableMediaSimulator()
        H = 16
        # One-shot pulse (not held): high theta damps the residual potential.
        u = torch.zeros((1, 1, H, H))
        r = torch.zeros((1, 1, H, H))
        g = torch.full((1, 1, 4, H, H), 0.18)
        theta = torch.full((1, 1, H, H), 0.90)
        pulse = InputEncoder(pulse_radius=1).encode_single([1.0], [(8, 8)], H)
        u1, r1 = media.step_input(u, r, g, theta, pulse=pulse)
        self.assertGreater(float(u1[0, 0, 8, 8]), 0.8)
        self.assertEqual(float(r1.sum()), 0.0)  # refractory unused
        u_cur, r_cur = u1, r1
        for _ in range(8):
            u_cur, r_cur = media.step_input(u_cur, r_cur, g, theta)
        self.assertLess(float(u_cur.max()), 0.05)

    def test_surrogate_height_scales_the_backward_pass(self):
        x = torch.tensor([-0.5, 0.0, 0.3], requires_grad=True)
        th = torch.full((3,), 0.5)
        med = ExcitableMediaSimulator()
        med.surrogate_beta, med.surrogate_height = 1.0, 0.3
        (gx,) = torch.autograd.grad(med.activate(x, th).sum(), x)
        expect = 0.3 / (1.0 + x.detach().abs()) ** 2
        self.assertTrue(torch.allclose(gx, expect))

    def test_rest_stays_dark(self):
        # Zero initial field stays zero without an external pulse.
        med = ExcitableMediaSimulator()
        H = 32
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros_like(u)
        g = torch.full((1, 1, 4, H, H), 0.78)
        th = torch.full((1, 1, H, H), 0.35)
        for _ in range(40):
            u, r = med.step_input(u, r, g, th)
        self.assertEqual(float(u.max()), 0.0)

    def test_soft_field_passes_gradient_to_conductances(self):
        # Held source on a resistive wire: arrival at a far cell has a usable d(peak)/dg.
        med = ExcitableMediaSimulator()
        H, W = 5, 24
        g = torch.full((1, 1, 4, H, W), 0.55, requires_grad=True)
        th = torch.full((1, 1, H, W), 0.35)
        u = torch.zeros(1, 1, H, W)
        r = torch.zeros_like(u)
        pulse = torch.zeros_like(u)
        pulse[..., 1:4, 1:4] = 1.0
        peak = u.new_zeros(())
        for _ in range(30):
            u, r = med.step_input(u, r, g, th, pulse=pulse)
            peak = torch.maximum(peak, u[0, 0, 2, 12])
        (gr,) = torch.autograd.grad(peak, g)
        self.assertGreater(float(gr.abs().sum()), 1e-4)
        self.assertGreater(float(peak), 0.05)

    def test_resistive_bulk_ignores_surrogate_flag(self):
        # Bulk step is always the soft resistive update; surrogate_beta only affects activate().
        def run(beta):
            med = ExcitableMediaSimulator()
            med.surrogate_beta = beta
            H, W = 5, 24
            g = torch.full((1, 1, 4, H, W), 0.55, requires_grad=True)
            th = torch.full((1, 1, H, W), 0.35)
            u = torch.zeros(1, 1, H, W)
            r = torch.zeros_like(u)
            pulse = torch.zeros_like(u)
            pulse[..., 1:4, 1:4] = 1.0
            trace = []
            for _ in range(30):
                u, r = med.step_input(u, r, g, th, pulse=pulse)
                trace.append(u)
            peak = torch.stack(trace)[:, 0, 0, 2, 12].max()
            (gr,) = torch.autograd.grad(peak, g)
            return torch.stack(trace).detach(), float(gr.abs().sum()), float(peak)
        exact_trace, exact_grad, peak = run(None)
        surr_trace, surr_grad, _ = run(1.0)
        self.assertTrue(torch.equal(exact_trace, surr_trace))
        self.assertGreater(peak, 0.05)
        self.assertGreater(exact_grad, 1e-4)
        self.assertAlmostEqual(exact_grad, surr_grad, places=5)

class TestWaveguideRouter(unittest.TestCase):
    def test_evaluation_uses_sharp_medium_and_restores_training_sharpness(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        model.set_sharpness(4.0)
        seen = []
        orig = model.forward
        def spy(*a, **k):
            seen.append(float(model.media.sharpness))
            return orig(*a, **k)
        model.forward = spy
        evaluate_routing(model, n=8, grid_size=20, batch_size=8, layout="fixed")
        self.assertTrue(seen and all(v == model.final_sharpness for v in seen))
        self.assertEqual(float(model.media.sharpness), 4.0)

    def test_evaluation_builds_no_autograd_graph(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        seen = []
        orig = model.forward
        def spy(*a, **k):
            seen.append(torch.is_grad_enabled())
            return orig(*a, **k)
        model.forward = spy
        evaluate_routing(model, n=8, grid_size=20, batch_size=8, layout="fixed")
        self.assertTrue(seen and not any(seen))

    def test_checkpoint_does_not_store_training_sharpness(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=8, use_checkpoint=False)
        model.set_sharpness(4.0)
        blob = routing_blob_from_model(model)
        self.assertNotIn("media.sharpness", blob["state_dict"])
        self.assertEqual(float(routing_model_from_blob(blob).media.sharpness), model.final_sharpness)


    def test_ca_reshapes_a_channel_live_from_the_waves(self):
        torch.manual_seed(0)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        with torch.no_grad():
            model.ca.mlp2.weight.normal_(0.0, 0.3)  # zero-initialised output layer: make h move
        model.eval()
        st = model.init_state(1, 24)
        pulse = model.encode_inputs(torch.tensor([[1.0, 0.0]]), torch.tensor([[[8, 4], [5, 8]]]), 24,
                                    torch.device("cpu"))
        g0 = st["g"].clone()
        with torch.no_grad():
            st = model.step_state(st, pulse=pulse)
            for _ in range(5):
                st = model.step_state(st)
        self.assertFalse(torch.equal(st["g"], g0))       # A's conductance changes during the episode
        self.assertEqual(tuple(st["u"].shape[:2]), (1, 2))  # A, B only

    def test_b_has_its_own_channel_and_never_reaches_p(self):
        torch.manual_seed(12)
        # Dark A prior so this test isolates channel separation (mid prior can leak A→P).
        model = WaveguideRouter(
            hidden_dim=8, mlp_dim=16, route_steps=24, use_checkpoint=False, a_init_g=0.18,
        )
        bits, tgt, pos, port = sample_routing_batch(4, 24, seed=1, layout="fixed")
        with torch.no_grad():
            out = model(bits, pos, port_positions=port, grid_size=24)
        self.assertEqual(tuple(out["final_state"]["u"].shape[:2]), (4, 2))  # A, B
        self.assertEqual(tuple(out["u_trace"].shape[2:3]), (1,))             # P reads A's channel only
        peaks = out["hard_peak"]  # (4, 2) = (P, S)
        self.assertLess(float(peaks[0].max()), 0.05)   # 00: silent A does not light P/S
        self.assertLess(float(peaks[1, 0]), 0.05)      # 10: dark A prior does not connect A→P
        self.assertLess(float(peaks[2].max()), 0.05)   # 01: B's potential stays on B's channel

    def test_encode_inputs_is_a_and_b_only(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=8, use_checkpoint=False)
        enc = model.encode_inputs(torch.tensor([[1.0, 1.0]]), torch.tensor([[[3, 3], [10, 10]]]), 20,
                                  torch.device("cpu"), port_positions=torch.tensor([[[15, 5], [5, 15]]]))
        self.assertEqual(tuple(enc.shape), (1, 2, 20, 20))
        self.assertEqual(float(enc[0, 0, 3, 3]), 1.0)
        self.assertEqual(float(enc[0, 0, 10, 10]), 0.0)
        self.assertEqual(float(enc[0, 1, 10, 10]), 1.0)
        # port_positions ignored: no P/S marker channels
        self.assertEqual(enc.shape[1], 2)

    def test_b_floods_on_bright_default_g(self):
        model = WaveguideRouter(
            hidden_dim=4, mlp_dim=8, warmup_steps=4, route_steps=32, use_checkpoint=False,
            default_g=0.65, a_init_g=0.18,
        )
        a, b, p = fixed_sites(24)
        state = model.init_state(1, 24)
        bits = torch.tensor([[0.0, 1.0]])
        pos = torch.tensor([[a, b]], dtype=torch.long)
        pulse = model.encode_inputs(bits, pos, 24, torch.device("cpu"))
        with torch.no_grad():
            for _ in range(32):
                state = model.step_state(state, pulse=pulse)
        ub = state["u"][0, 1]
        self.assertGreater(float((ub > 0.05).float().mean()), 0.5)  # lattice-wide flood
        self.assertLess(float(state["u"][0, 0].max()), 0.05)       # A stays dark

    def test_a_init_g_is_independent_of_default_g(self):
        model = WaveguideRouter(
            hidden_dim=4, mlp_dim=8, route_steps=4, use_checkpoint=False,
            default_g=0.65, a_init_g=0.40,
        )
        prior = float(torch.logit(torch.tensor(0.40 / model.g_max)))
        self.assertTrue(torch.allclose(model.cfg_g_head.bias, torch.full_like(model.cfg_g_head.bias, prior)))
        st = model.init_state(1, 20)
        # Warmup imprints locally; lattice mean stays near A's mid prior, not B's flood floor.
        self.assertAlmostEqual(float(st["g"].mean()), model.a_init_g, delta=0.08)
        self.assertFalse(torch.allclose(st["g"], torch.full_like(st["g"], model.default_g), atol=1e-3))
        model.set_default_g(0.5)
        self.assertAlmostEqual(model.default_g, 0.5)
        # B medium change must not rebias A's cfg prior
        self.assertTrue(torch.allclose(model.cfg_g_head.bias, torch.full_like(model.cfg_g_head.bias, prior)))
        blob = routing_blob_from_model(model)
        self.assertEqual(blob["spec"]["a_init_g"], model.a_init_g)
        self.assertEqual(blob["spec"]["default_g"], model.default_g)
        loaded = routing_model_from_blob(blob)
        self.assertAlmostEqual(loaded.a_init_g, 0.40)
        self.assertAlmostEqual(loaded.default_g, 0.5)

    def test_configuration_sets_baseline_wires_from_the_beacons(self):
        torch.manual_seed(21)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, warmup_steps=20, route_steps=8, use_checkpoint=False)
        # Non-zero config mlp2: warmup beacons imprint immediately (no weight hack needed).
        self.assertGreater(float(model.config_ca.mlp2.weight.abs().sum()), 0.0)
        self.assertEqual(float(model.ca.mlp2.weight.abs().sum()), 0.0)  # run CA stays identity at init
        st = model.init_state(1, 24)
        self.assertGreater(float((st["g_dir"] - model.a_init_g).abs().max()), 1e-3)  # beacons shaped the wires
        # Moving a terminal changes the configured wires.
        moved = model.init_state(1, 24, input_positions=torch.tensor([[[5, 5], [18, 18]]]))
        self.assertFalse(torch.allclose(st["g_dir"], moved["g_dir"]))

    def test_run_ca_adds_to_the_baseline(self):
        torch.manual_seed(22)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, warmup_steps=12, route_steps=8, use_checkpoint=False)
        st = model.init_state(1, 24)
        # Before the run CA has acted (h = 0, zero-biased run heads), A's field is the baseline.
        self.assertTrue(torch.allclose(st["g"], st["g_dir"], atol=1e-6))
        self.assertEqual(float(model.g_head.bias.abs().sum()), 0.0)
        self.assertFalse(hasattr(model, "theta_head"))

    def test_gradients_reach_the_configuration_network(self):
        torch.manual_seed(23)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, warmup_steps=12, route_steps=20, use_checkpoint=False)
        model.media.surrogate_beta = 1.0
        bits, tgt, pos, port = sample_routing_batch(4, 20, seed=7, layout="fixed")
        out = model(bits, pos, port_positions=port, grid_size=20)
        routing_loss(out, tgt)[0].backward()
        for name in ("config_ca", "cfg_g_head", "cfg_theta_head"):
            mod = getattr(model, name)
            self.assertGreater(float(sum(p.grad.abs().sum() for p in mod.parameters() if p.grad is not None)), 0.0, name)

    def test_fresh_model_starts_at_the_a_init_prior(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=12, use_checkpoint=False)
        prior = float(torch.logit(torch.tensor(model.a_init_g / model.g_max)))
        self.assertTrue(torch.allclose(model.cfg_g_head.bias, torch.full_like(model.cfg_g_head.bias, prior)))
        st = model.init_state(1, 20)
        self.assertAlmostEqual(float(st["g"].mean()), model.a_init_g, delta=0.08)
        self.assertAlmostEqual(float(st["theta"].mean()), model.default_theta, delta=0.05)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))  # nothing frozen

    def test_spatial_translation_equivariance(self):
        torch.manual_seed(1)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        model.eval()
        bits = torch.tensor([[1.0, 0.0]])
        pos1 = torch.tensor([[[4, 5], [10, 11]]])
        port1 = torch.tensor([[[12, 13], [20, 4]]])  # (P, S)
        shift_y, shift_x = 7, 9
        pos2 = torch.stack([(pos1[:, :, 0] + shift_y) % 24, (pos1[:, :, 1] + shift_x) % 24], dim=-1)
        port2 = torch.stack([(port1[:, :, 0] + shift_y) % 24, (port1[:, :, 1] + shift_x) % 24], dim=-1)
        with torch.no_grad():
            o1 = model(bits, pos1, port_positions=port1, grid_size=24)
            o2 = model(bits, pos2, port_positions=port2, grid_size=24)
        self.assertTrue(torch.allclose(o1["logits"], o2["logits"], atol=1e-4))
        self.assertTrue(torch.allclose(o1["coverage"], o2["coverage"], atol=1e-4))

    def test_forward_backward_gradients_reach_the_ca_and_heads(self):
        torch.manual_seed(2)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=20, use_checkpoint=False)
        with torch.no_grad():
            model.ca.mlp2.weight.normal_(0.0, 0.05)
        model.media.surrogate_beta = 1.0
        bits, tgt, pos, port = sample_routing_batch(4, 20, seed=7, layout="fixed")
        out = model(bits, pos, port_positions=port, grid_size=20)
        loss, _ = routing_loss(out, tgt)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name in ("ca", "g_head"):
            mod = getattr(model, name)
            self.assertGreater(float(sum(p.grad.abs().sum() for p in mod.parameters() if p.grad is not None)), 0.0, name)
        # Leaky residual α must receive gradients.
        self.assertIsNotNone(model.ca.decay_raw.grad)
        self.assertGreater(float(model.ca.decay_raw.grad.abs().sum()), 0.0)

    def test_balanced_accuracy_scores_always_silent_as_chance(self):
        targets = torch.tensor([[0.0], [1.0], [0.0], [0.0]])  # transistor: one firing case
        self.assertAlmostEqual(balanced_accuracy(torch.zeros(4, 1), targets), 0.5)   # always silent
        self.assertAlmostEqual(balanced_accuracy(targets.clone(), targets), 1.0)
        self.assertAlmostEqual(balanced_accuracy(torch.ones(4, 1), targets), 0.5)    # always fire

    def test_loss_is_class_balanced_bce(self):
        targets = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
        logits = torch.tensor([[-1.0], [0.5], [-2.0], [0.3]])
        # fn_weight=1: equal class means (legacy balanced BCE).
        loss, plain = routing_loss({"logits": logits}, targets, fn_weight=1.0)
        per = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none").view(-1)
        self.assertAlmostEqual(float(loss), float(0.5 * per[1] + 0.5 * per[[0, 2, 3]].mean()), places=6)
        self.assertAlmostEqual(float(plain), float(per.mean()), places=6)
        silent, _ = routing_loss({"logits": torch.full((4, 1), -3.0)}, targets, fn_weight=1.0)
        fire, _ = routing_loss({"logits": torch.full((4, 1), 3.0)}, targets, fn_weight=1.0)
        self.assertAlmostEqual(float(silent), float(fire), places=5)
        # Default fn_weight=2: missing a fire costs more than wrongly firing.
        silent2, _ = routing_loss({"logits": torch.full((4, 1), -3.0)}, targets, fn_weight=2.0)
        fire2, _ = routing_loss({"logits": torch.full((4, 1), 3.0)}, targets, fn_weight=2.0)
        self.assertGreater(float(silent2), float(fire2))
        # Same weight applies to both output columns (P and S).
        both = torch.tensor([[0., 0.], [1., 0.], [0., 0.], [0., 1.]])
        miss_p = routing_loss({"logits": torch.tensor([[-4., -4.], [-4., -4.], [-4., -4.], [-4., 4.]])}, both, fn_weight=2.0)[0]
        miss_s = routing_loss({"logits": torch.tensor([[-4., -4.], [4., -4.], [-4., -4.], [-4., -4.]])}, both, fn_weight=2.0)[0]
        self.assertAlmostEqual(float(miss_p), float(miss_s), places=5)

    def test_forward_exposes_drive_peak_on_a_channel(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, warmup_steps=8, route_steps=12, use_checkpoint=False)
        bits, _, pos, port = sample_routing_batch(4, 20, seed=1, layout="fixed")
        with torch.no_grad():
            out = model(bits, pos, port_positions=port, grid_size=20)
        self.assertEqual(tuple(out["drive_peak"].shape), (4, 1, 20, 20))

    def test_going_silent_is_worse_than_flooding_with_a_sink(self):
        # Cases 00, 10, 01, 11; outputs (P, S). Flooded medium: A reaches P and S whenever it fires.
        targets = torch.tensor([[0., 0.], [1., 0.], [0., 0.], [0., 1.]])
        flooded = torch.tensor([[-4., -4.], [4., 4.], [-4., -4.], [4., 4.]])
        silent = torch.full((4, 2), -4.0)
        l_flood, _ = routing_loss({"logits": flooded}, targets)
        l_silent, _ = routing_loss({"logits": silent}, targets)
        self.assertGreater(float(l_silent), float(l_flood))  # dimming everything no longer pays

    def test_learning_rate_warmup(self):
        from excitable_ca.routing import lr_at
        self.assertAlmostEqual(lr_at(1, 3e-4, 50), 3e-4 / 50)
        self.assertAlmostEqual(lr_at(25, 3e-4, 50), 1.5e-4)
        self.assertAlmostEqual(lr_at(50, 3e-4, 50), 3e-4)
        self.assertAlmostEqual(lr_at(500, 3e-4, 50), 3e-4)
        self.assertAlmostEqual(lr_at(1, 3e-4, 0), 3e-4)

    def test_switch_targets(self):
        bits, tgt, _, _ = sample_routing_batch(8, 24, seed=2, layout="fixed")
        a, b = bits[:, 0] > 0.5, bits[:, 1] > 0.5
        self.assertTrue(torch.equal(tgt[:, 0], (a & ~b).float()))  # P: A and not B
        self.assertTrue(torch.equal(tgt[:, 1], (a & b).float()))   # S: A and B (diverted)

    def test_step_state_matches_forward(self):
        torch.manual_seed(5)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        with torch.no_grad():
            model.ca.mlp2.weight.normal_(0.0, 0.3)
        model.eval()
        bits, _, pos, port = sample_routing_batch(4, 20, seed=1, layout="fixed")
        with torch.no_grad():
            out = model(bits, pos, port_positions=port, grid_size=20)
            state = model.init_state(4, 20, port_positions=port, input_positions=pos)
            pulse = model.encode_inputs(bits, pos, 20, torch.device("cpu"))
            for _ in range(16):
                state = model.step_state(state, pulse=pulse)
        self.assertTrue(torch.allclose(state["u"], out["final_state"]["u"], atol=1e-5))
        self.assertTrue(torch.allclose(state["h"], out["final_state"]["h"], atol=1e-5))
        self.assertTrue(torch.allclose(state["g"], out["g"], atol=1e-5))

    def test_inputs_change_the_field(self):
        torch.manual_seed(6)
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        with torch.no_grad():
            model.ca.mlp2.weight.normal_(0.0, 0.3)
        model.eval()
        _, _, pos, port = sample_routing_batch(4, 20, seed=1, layout="fixed")
        pos, port = pos[:2], port[:2]
        bits = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
        with torch.no_grad():
            out = model(bits, pos, port_positions=port, grid_size=20)
        self.assertGreater(float((out["g"][1] - out["g"][0]).abs().max()), 1e-5)  # B's wave reshapes A's medium

    def test_pre_single_ca_checkpoints_are_rejected(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=12, use_checkpoint=False)
        blob = routing_blob_from_model(model)
        self.assertEqual(routing_model_from_blob(blob).logic, model.logic)
        del blob["spec"]["arch"]
        with self.assertRaises(ValueError):
            routing_model_from_blob(blob)

    def test_random_layouts_are_fully_random_but_solvable(self):
        gen = torch.Generator()
        gen.manual_seed(0)
        pos, port = sample_layouts(300, 64, generator=gen, route_steps=96)
        self.assertEqual(tuple(port.shape), (300, 2, 2))  # (P, S)
        cheb = lambda u, v: max(min(abs(u[0] - v[0]), 64 - abs(u[0] - v[0])), min(abs(u[1] - v[1]), 64 - abs(u[1] - v[1])))
        for i in range(300):
            a, b = tuple(pos[i, 0].tolist()), tuple(pos[i, 1].tolist())
            p, sk = tuple(port[i, 0].tolist()), tuple(port[i, 1].tolist())
            self.assertTrue(layout_solvable(a, b, p, 64, 96, sink=sk))
            self.assertLessEqual(torus_manhattan(a, b, 64, 64) + torus_manhattan(b, p, 64, 64), 86)
            self.assertLessEqual(torus_manhattan(a, b, 64, 64) + torus_manhattan(b, sk, 64, 64), 86)
            self.assertGreaterEqual(cheb(p, sk), 8)  # sink distinguishable from the output
        rel = {tuple((pos[i, 0] - port[i, 0]).tolist()) for i in range(300)}
        self.assertGreater(len(rel), 250)
        self.assertFalse(layout_solvable((0, 0), (32, 32), (0, 2), 64, 96))   # far detour, too slow
        self.assertFalse(layout_solvable((10, 10), (11, 12), (30, 30), 64, 96))  # A and B overlap
        self.assertFalse(layout_solvable((10, 10), (10, 30), (30, 30), 64, 96, sink=(31, 31)))  # S on top of P
        with self.assertRaises(ValueError):  # window too short for any layout: fail, don't hang
            sample_layouts(1, 20, route_steps=16)

    def test_fixed_batch_groups_are_complete_case_sets(self):
        bits, tgt, _, _ = sample_routing_batch(12, 64, seed=4, layout="fixed")
        quad = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        for g in range(3):
            self.assertTrue(torch.equal(bits[4 * g:4 * g + 4], quad))

    def test_active_cases_drop_silence(self):
        bits, tgt, pos, port = sample_routing_batch(8, 64, seed=3, layout="random", cases="active")
        self.assertEqual(tuple(pos.shape), (8, 2, 2))
        pair = torch.tensor([[1., 0.], [1., 1.]])
        pair_tgt = torch.tensor([[1., 0.], [0., 1.]])
        for g in range(4):
            sl = slice(2 * g, 2 * g + 2)
            self.assertTrue(torch.equal(bits[sl], pair))
            self.assertTrue(torch.equal(tgt[sl], pair_tgt))
            self.assertTrue(bool((pos[sl] == pos[2 * g]).all()) and bool((port[sl] == port[2 * g]).all()))
        fixed_bits, fixed_tgt, _, _ = sample_routing_batch(2, 64, layout="fixed", cases="active")
        self.assertTrue(torch.equal(fixed_bits, pair))
        self.assertTrue(torch.equal(fixed_tgt, pair_tgt))
        with self.assertRaises(ValueError):
            sample_routing_batch(3, 64, layout="random", cases="active")

    def test_random_batch_runs_each_layout_on_all_four_cases(self):
        bits, tgt, pos, port = sample_routing_batch(16, 64, seed=3, layout="random")
        self.assertEqual(tuple(pos.shape), (16, 2, 2))
        for g in range(4):
            sl = slice(4 * g, 4 * g + 4)
            self.assertTrue(torch.equal(bits[sl], torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])))
            self.assertTrue(torch.equal(tgt[sl], torch.tensor([[0., 0.], [1., 0.], [0., 0.], [0., 1.]])))
            self.assertTrue(bool((pos[sl] == pos[4 * g]).all()) and bool((port[sl] == port[4 * g]).all()))
        with self.assertRaises(ValueError):
            sample_routing_batch(6, 64, layout="random")

    def test_jittered_layouts_stay_near_fixed_and_solvable(self):
        gen = torch.Generator()
        gen.manual_seed(2)
        a0, b0, p0 = fixed_sites(64)
        s0 = fixed_sink(64)
        pos, port = sample_jittered_layouts(40, 64, jitter=3, generator=gen, route_steps=96)
        self.assertEqual(tuple(pos.shape), (40, 2, 2))

        def cheb(u, v):
            dy = min(abs(u[0] - v[0]), 64 - abs(u[0] - v[0]))
            dx = min(abs(u[1] - v[1]), 64 - abs(u[1] - v[1]))
            return max(dy, dx)

        for i in range(40):
            a, b = tuple(pos[i, 0].tolist()), tuple(pos[i, 1].tolist())
            p, sk = tuple(port[i, 0].tolist()), tuple(port[i, 1].tolist())
            self.assertTrue(layout_solvable(a, b, p, 64, 96, sink=sk))
            self.assertLessEqual(cheb(a, a0), 3)
            self.assertLessEqual(cheb(b, b0), 3)
            self.assertLessEqual(cheb(p, p0), 3)
            self.assertLessEqual(cheb(sk, s0), 3)
        bits, _, pos2, _ = sample_routing_batch(8, 64, seed=5, layout="jitter", jitter=2)
        self.assertEqual(tuple(pos2.shape), (8, 2, 2))
        self.assertTrue(torch.equal(bits[:4], torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])))

    def test_curriculum_layout_schedule(self):
        # Two-phase only: fixed for fixed_frac of progress, then random. No jitter stage.
        self.assertEqual(curriculum_layout_at(1, 1000, fixed_frac=0.5)[0], "fixed")
        self.assertEqual(curriculum_layout_at(500, 1000, fixed_frac=0.5)[0], "fixed")
        lay, radius, label = curriculum_layout_at(501, 1000, fixed_frac=0.5)
        self.assertEqual(lay, "random")
        self.assertEqual(radius, 0)
        self.assertEqual(label, "random")
        self.assertEqual(curriculum_layout_at(1000, 1000, fixed_frac=0.5)[0], "random")
        # Legacy jitter kwargs are accepted but ignored.
        self.assertEqual(curriculum_layout_at(200, 1000, fixed_frac=0.1, jitter_frac=0.3, jitter_max=10)[0], "random")

    def test_set_default_g_does_not_rebias_a_prior(self):
        model = WaveguideRouter(
            hidden_dim=4, mlp_dim=8, route_steps=4, use_checkpoint=False,
            default_g=0.65, a_init_g=0.18,
        )
        prior = model.cfg_g_head.bias.detach().clone()
        model.set_default_g(0.40)
        self.assertAlmostEqual(model.default_g, 0.40)
        self.assertTrue(torch.allclose(model.cfg_g_head.bias, prior))
        model.set_a_init_g(0.25)
        self.assertAlmostEqual(model.a_init_g, 0.25)
        self.assertTrue(torch.allclose(model.cfg_g_head.bias, torch.full_like(model.cfg_g_head.bias, model.default_logit)))

    def test_heldout_eval_reports_per_layout_solved_fraction(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=48, use_checkpoint=False)
        m = evaluate_routing(model, n=16, grid_size=32, layout="random", batch_size=8)
        self.assertIn("layouts_solved", m)
        self.assertGreaterEqual(m["layouts_solved"], 0.0)
        self.assertLessEqual(m["layouts_solved"], m["acc"] + 1e-9)

    def test_fixed_sites_are_shared_by_every_episode(self):
        a64, b64, p64 = fixed_sites(64)
        self.assertEqual((a64, b64, p64), ((32, 4), (29, 16), (32, 32)))
        dist = lambda u, v, n=64: (min(abs(u[0] - v[0]), n - abs(u[0] - v[0]))
                                   + min(abs(u[1] - v[1]), n - abs(u[1] - v[1])))
        # Straight signal wire: A on P's row, direct route shorter than the way round the torus.
        self.assertEqual(a64[0], p64[0])
        self.assertLess(p64[1] - a64[1], 64 - (p64[1] - a64[1]))
        # Gate beside the wire, off it by 3 rows, between A and P: it reaches its gate point
        # on the wire (Chebyshev, the modulator's reach) well before A's wave does.
        x = (p64[0], b64[1])
        self.assertTrue(a64[1] < b64[1] < p64[1])
        self.assertEqual(abs(b64[0] - p64[0]), 3)
        self.assertLess(max(abs(b64[0] - x[0]), abs(b64[1] - x[1])), dist(a64, x))
        bits, _, pos, port = sample_routing_batch(8, 64, seed=1, layout="fixed")
        self.assertTrue(torch.equal(pos, torch.tensor([a64, b64]).view(1, 2, 2).repeat(8, 1, 1)))
        self.assertTrue(torch.equal(port, torch.tensor([[p64, fixed_sink(64)]]).repeat(8, 1, 1)))
        self.assertEqual(tuple(sorted(bits[:, 0].tolist() + bits[:, 1].tolist())), tuple([0.0] * 8 + [1.0] * 8))

    def test_default_batch_is_position_randomized(self):
        bits, tgt, pos, port = sample_routing_batch(8, 64, seed=11)
        self.assertEqual(tuple(pos.shape), (8, 2, 2))
        self.assertEqual(tuple(port.shape), (8, 2, 2))
        # Two layouts x four cases: positions must differ across layout groups.
        self.assertFalse(bool((pos[0] == pos[4]).all()))

    def test_grid_size_invariance(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=16, use_checkpoint=False)
        model.eval()
        for size in (16, 24, 32):
            bits, tgt, pos, port = sample_routing_batch(4, size, seed=3, layout="fixed")
            with torch.no_grad():
                out = model(bits, pos, port_positions=port, grid_size=size)
            self.assertEqual(out["u_trace"].shape, (4, 16, 1, size, size))
            self.assertEqual(out["logits"].shape, (4, 2))  # (P, S)

    def test_checkpoint_roundtrip_and_id(self):
        model = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=12, use_checkpoint=False)
        blob = routing_blob_from_model(model, {"run": "abcd", "step": 25})
        self.assertTrue(blob["_waveguide_router"])
        self.assertEqual(blob["checkpoint_id"], "abcd-25")
        self.assertTrue(gene_code(blob).startswith("WG-"))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "route_abcd_gen25_1.0000_cov0.120.pt")
            torch.save(blob, path)
            self.assertEqual(checkpoint_id_of_file(path), "abcd-25")
            loaded = routing_model_from_blob(torch.load(path, map_location="cpu", weights_only=False))
            self.assertTrue(all(p.requires_grad for p in loaded.parameters()))
            for k, v in model.state_dict().items():
                self.assertTrue(torch.allclose(v, loaded.state_dict()[k]))

    def test_fixed_layout_training_uses_each_case_once(self):
        import contextlib, io
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(buf):
            train_routing_job(grid_size=20, steps=1, batch_size=16, warmup_steps=8, route_steps=32,
                              hidden_dim=8, mlp_dim=16, eval_every=1, save_every=1, heldout_n=128,
                              layout="fixed", status_writer=lambda u: None, save_dir=tmp, run_id="feed",
                              device=torch.device("cpu"))
        log = buf.getvalue()
        # the task trains on its two active cases (10: P fires, 11: S fires), each once per fixed-layout step
        self.assertIn("batch=2 ", log)
        self.assertIn("2 episodes, fixed layout, each active case once", log)

    def test_train_routing_job_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            updates = []
            best = train_routing_job(
                grid_size=20,
                steps=2,
                batch_size=4,
                route_steps=32,
                hidden_dim=8,
                mlp_dim=16,
                eval_every=1,
                save_every=2,
                heldout_n=8,
                status_writer=updates.append,
                save_dir=tmp,
                run_id="beef",
                device=torch.device("cpu"),
            )
            self.assertIsNotNone(best)
            self.assertTrue(os.path.isfile(best))
            self.assertTrue(any(u.get("kind") == "route" and "hist_row" in u for u in updates))
            # Checkpoints carry the optimizer state, and resuming restores it.
            blob = torch.load(best, map_location="cpu", weights_only=False)
            self.assertIn("optimizer", blob)
            self.assertTrue(blob["optimizer"]["state"])
            resumed = train_routing_job(
                seed_path=best, grid_size=20, steps=1, batch_size=4, warmup_steps=16, route_steps=32,
                hidden_dim=8, mlp_dim=16, eval_every=1, save_every=1, heldout_n=8,
                status_writer=lambda u: None, save_dir=tmp, run_id="cafe", device=torch.device("cpu"),
            )
            self.assertIsNotNone(resumed)


class TestViewerCutover(unittest.TestCase):
    def test_theta_overlay_colours_low_blue_default_white_high_red(self):
        import main

        r = main.Renderer(3)
        r.input_view_enabled = r.output_view_enabled = False
        r.theta_view_enabled = True
        theta = torch.tensor([[0.35, 0.50, 0.90]] * 3)
        img = r.render({"theta": theta, "g": torch.full((4, 3, 3), 0.65)})
        low, mid, high = img[:3, 0, 0], img[:3, 0, 1], img[:3, 0, 2]
        self.assertGreater(float(low[2]), float(low[0]))     # blue-ish
        self.assertGreater(float(high[0]), float(high[2]))   # red-ish
        self.assertGreater(float(mid.min()), 0.7)            # near white

    def test_theta_and_modulation_overlays_auto_scale(self):
        import main

        r = main.Renderer(3)
        r.input_view_enabled = r.output_view_enabled = False
        r.theta_view_enabled = True
        # A small shift (0.50 -> 0.53) still gets full colour, and the range is reported.
        theta = torch.tensor([[0.50, 0.515, 0.53]] * 3)
        img = r.render({"theta": theta, "g": torch.full((4, 3, 3), 0.65)})
        self.assertGreater(float(img[0, 0, 2] - img[2, 0, 2]), 0.3)  # 0.53 is clearly red
        self.assertIn("0.500-0.530", r._theta_range_txt)
        r.theta_view_enabled = False
        r.delta_view_enabled = True
        dz = torch.tensor([[0.0, -0.1, 0.05]] * 3)
        img = r.render({"mod_delta": dz, "g": torch.full((4, 3, 3), 0.65)})
        self.assertGreater(float(img[0, 0, 1]), float(img[0, 0, 0]) + 0.3)  # -0.1 (closing) clearly orange
        self.assertIn("full at 0.10", r._mod_range_txt)

    def test_conduction_map_matches_threshold_physics(self):
        import main

        theta = torch.full((1, 4), 0.5)
        g = torch.zeros(4, 1, 4)
        g[:, 0, 0] = torch.tensor([0.7, 0.1, 0.1, 0.1])   # only from the left: wave travels right
        g[:, 0, 1] = 0.7                                   # every direction: open
        g[:, 0, 2] = torch.tensor([0.3, 0.1, 0.3, 0.1])   # left+up only together (diagonal front)
        g[:, 0, 3] = 0.1                                   # blocked
        single, pair_only, fx, fy = main.conduction_map(g, theta)
        self.assertEqual(single[:, 0, 0].tolist(), [True, False, False, False])
        self.assertEqual((float(fx[0, 0]), float(fy[0, 0])), (1.0, 0.0))
        self.assertTrue(bool(single[:, 0, 1].all()))
        self.assertEqual((float(fx[0, 1]), float(fy[0, 1])), (0.0, 0.0))
        self.assertTrue(bool(pair_only[0, 2]) and not bool(single[:, 0, 2].any()))
        self.assertFalse(bool(single[:, 0, 3].any()) or bool(pair_only[0, 3]))

    def test_conduction_arrows_follow_flow_and_skip_open(self):
        import main

        theta = torch.full((8, 8), 0.5)
        g = torch.full((4, 8, 8), 0.1)
        g[0, 2, 3] = 0.8  # from left → travel +x
        g[:, 4, 4] = 0.8  # open (isotropic) → no arrow
        _, _, fx, fy = main.conduction_map(g, theta)
        samples = main.conduction_arrow_samples(fx, fy, stride=1)
        by_cell = {(py, px): (ux, uy) for py, px, ux, uy in samples}
        self.assertEqual(by_cell[(2, 3)], (1.0, 0.0))
        self.assertNotIn((4, 4), by_cell)

    def test_randomize_button_requests_new_layout(self):
        import main

        r = main.Renderer(24)
        r._transport_hits = [(0, 0, 10, 10, "restart"), (20, 0, 10, 10, "randomize")]
        self.assertTrue(r.click_transport(25, 5))
        self.assertTrue(r._randomize_request)
        self.assertFalse(r._restart)
        # What the main loop does with the request: a new filtered random layout.
        sim = main.Simulation(enable_debug=False, world_size=64)
        sim.manager.use_random_layout()
        a, b = sim.manager.input_positions
        self.assertTrue(main.layout_solvable(a, b, sim.manager.port_position, 64, sim.manager.model.route_steps))

    def test_mod_delta_is_zero_without_input_and_follows_the_wave(self):
        import main

        sim = main.Simulation(enable_debug=False, world_size=24)
        with torch.no_grad():
            sim.manager.model.ca.mlp2.weight.normal_(0.0, 0.3)
        sim.manager.set_inputs(0, 0)
        sim.manager.begin_episode()
        for _ in range(10):
            sim.update_simulation()
        self.assertEqual(float(sim.frame()["mod_delta"].abs().max()), 0.0)  # 00 is its own baseline
        sim.manager.set_inputs(1, 0)
        sim.manager.begin_episode()
        snap = sim.manager.snapshot_state()
        for _ in range(10):
            sim.update_simulation()
        dz = sim.frame()["mod_delta"]
        self.assertEqual(tuple(dz.shape), (24, 24))
        self.assertGreater(float(dz.abs().max()), 0.0)
        sim.manager.restore_state(snap)  # scrubbing back restores the baseline too
        self.assertEqual(float(sim.frame()["mod_delta"].abs().max()), 0.0)

    def test_checkpoint_window_maps_to_chart_positions_by_step(self):
        import main

        gens = [1, 10, 20, 30, 40, 50]           # evaluation steps (chart points)
        self.assertEqual(main.hist_position(gens, 1), 0.0)
        self.assertEqual(main.hist_position(gens, 30), 3.0)
        self.assertAlmostEqual(main.hist_position(gens, 25), 2.5)   # checkpoint between evaluations
        self.assertEqual(main.hist_position(gens, 0), 0.0)          # clamped
        self.assertEqual(main.hist_position(gens, 99), 5.0)

    def test_clicking_the_chart_track_selects_the_nearest_checkpoint(self):
        import main

        r = main.Renderer(24)
        r._gen_rows = [{"gen": g} for g in (1, 25, 50, 75, 100)]   # checkpoints every 25 steps
        r._hist_gens = list(range(0, 101, 10))                      # evaluations every 10 steps
        r._gen_vis = 2
        r._range_tracks = [(0, 0, 100, 12, len(r._hist_gens))]
        self.assertTrue(r.click_range(70, 5))                        # step 70 -> nearest checkpoint 75 (index 3)
        self.assertEqual(r._gen_scroll, 2)                           # 75 centred in a 2-row window
        self.assertTrue(r.click_range(0, 5))
        self.assertEqual(r._gen_scroll, 0)

    def test_p_and_s_glow_use_different_colours(self):
        import main

        self.assertNotEqual(main.P_GLOW, main.S_GLOW)
        r = main.Renderer(9)
        r.input_view_enabled = False
        r.output_view_enabled = True
        u = torch.zeros(9, 9)
        u[1, 1] = 1.0   # A's wave at P
        u[7, 7] = 1.0   # and at S
        img = r.render({"u": u, "port_position": (1, 1), "sink_position": (7, 7), "g": torch.full((4, 9, 9), 0.65)})
        p_px, s_px = img[:3, 1, 1], img[:3, 7, 7]
        self.assertTrue(torch.allclose(p_px, torch.tensor(main.P_GLOW[:3], dtype=p_px.dtype).to(p_px.device), atol=1e-4))
        self.assertTrue(torch.allclose(s_px, torch.tensor(main.S_GLOW[:3], dtype=s_px.dtype).to(s_px.device), atol=1e-4))

    def test_viewer_trace_records_s(self):
        import main

        sim = main.Simulation(enable_debug=False, world_size=24)
        r = main.Renderer(24)
        sim.manager.set_inputs(1, 1)
        sim.manager.begin_episode()
        data = sim.update_simulation()
        sample = r._sample_trace(data)
        self.assertEqual(len(sample), 7)  # err, P, target P, A, B, S, target S
        self.assertEqual(sample[6], 1.0)  # S target for case 11

    def test_port_legend_matches_grid_markers(self):
        import main

        names = [name for _, name in main.PORT_LEGEND]
        self.assertEqual(names, ["A signal", "B control", "P out", "S sink"])
        self.assertEqual(len({c for c, _ in main.PORT_LEGEND}), 4)  # four distinct colours

    def test_layer_color_keys_label_every_filter_swatch(self):
        import main

        titles = [t for t, _ in main.LAYER_COLOR_KEYS]
        self.assertEqual(titles, [
            "waves [Q]", "port glow [W]", "threshold [T]", "modulation [H]", "conducts [C]",
        ])
        for title, keys in main.LAYER_COLOR_KEYS:
            self.assertGreaterEqual(len(keys), 2, title)  # multi-colour filters
            labels = [lab for _, lab in keys]
            self.assertEqual(len(labels), len(set(labels)), title)
            colours = [c for c, _ in keys]
            self.assertEqual(len(colours), len({tuple(c) for c in colours}), title)

    def test_route_verdict(self):
        import main

        self.assertEqual(main.route_verdict(None)[0], "waiting for first step")
        self.assertEqual(main.route_cases(), (("10", "->P"), ("11", "->S")))
        self.assertEqual(main.route_verdict([1.0, 0.5], coverage=0.10)[0], "SWITCH 1/2 cases solved")
        # Legacy 4-tuple hist still reads active slots (q10, q11).
        self.assertEqual(main.route_verdict([1.0, 0.5, 1.0, 1.0], coverage=0.10)[0], "SWITCH 1/2 cases solved")
        self.assertEqual(main.route_verdict([1.0, 1.0])[0], "SWITCH solved (A->P, B diverts to S)")

    def test_viewer_frame_reports_p_and_s(self):
        import main

        sim = main.Simulation(enable_debug=False, world_size=24)
        sim.manager.set_inputs(1, 1)
        sim.manager.begin_episode()
        data = sim.update_simulation()
        self.assertEqual(data["target"], 0.0)    # P: A and not B
        self.assertEqual(data["target_s"], 1.0)  # S: A and B
        self.assertIn("episode_peak_s", data)
        self.assertIn("sink_position", data)

    def test_simulation_manager_and_guide_field_render(self):
        import main

        sim = main.Simulation(enable_debug=False, world_size=24)
        self.assertIsInstance(sim.manager.model, WaveguideRouter)
        sim.manager.set_inputs(1, 0)
        self.assertEqual(sim.manager.target_or(), 1.0)
        sim.manager.set_inputs(1, 1)
        expect_11 = 1.0 if sim.manager.model.logic in ("or", "and") else 0.0
        self.assertEqual(sim.manager.target_or(), expect_11)
        sim.manager.set_inputs(0, 0)
        self.assertEqual(sim.manager.target_or(), 0.0)
        a_pos, b_pos, p_pos = fixed_sites(24)
        self.assertEqual(tuple(sim.manager.input_positions), (a_pos, b_pos))
        self.assertEqual(tuple(sim.manager.port_position), p_pos)
        sim.manager.begin_episode()
        self.assertEqual(tuple(sim.manager.input_positions), (a_pos, b_pos))
        self.assertEqual(tuple(sim.manager.port_position), p_pos)

        sim.manager.set_inputs(1, 0)
        sim.manager.begin_episode()
        data = sim.update_simulation()
        self.assertIn("u", data)
        self.assertIn("g", data)
        self.assertEqual(tuple(data["g"].shape), (4, 24, 24))

        renderer = main.Renderer(24)
        renderer.theta_view_enabled = True
        renderer.conduction_view_enabled = True
        img = renderer.render(data)
        self.assertEqual(tuple(img.shape), (4, 24, 24))
        self.assertTrue(torch.isfinite(img).all())

    def test_checkpoint_pattern_only_matches_route(self):
        import main

        self.assertIsNotNone(main.CHECKPOINT_NAME_PATTERN.match("route_7d61_gen100_1.0000_cov0.120.pt"))
        self.assertIsNone(main.CHECKPOINT_NAME_PATTERN.match("cnn_field_8706_gen100_1.0000.pt"))

    def test_load_checkpoint_rejects_non_router(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.pt")
            torch.save({"_learned_ca_excitable": True}, bad)
            with self.assertRaises(ValueError):
                main.load_checkpoint(bad)

            good = os.path.join(tmp, "route_cafe_gen1_1.0000_cov0.500.pt")
            m = WaveguideRouter(hidden_dim=8, mlp_dim=16, route_steps=8)
            torch.save(routing_blob_from_model(m, {"run": "cafe", "step": 1}), good)
            loaded = main.load_checkpoint(good)
            self.assertIsInstance(loaded, WaveguideRouter)

    def test_panel_filters_out_non_route_jobs(self):
        import main

        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                os.makedirs(os.path.join("data", "jobs"), exist_ok=True)
                with open(os.path.join("data", "jobs", "old_xor.json"), "w") as f:
                    json.dump({"run": "8706", "kind": "xor", "status": "stopped", "gen": 100, "total": 100, "best": 1.0}, f)
                with open(os.path.join("data", "jobs", "route_run.json"), "w") as f:
                    json.dump({"run": "7d61", "kind": "route", "status": "stopped", "gen": 50, "total": 2000, "best": 1.0}, f)
                r = main.Renderer(24)
                past = r._past_jobs()
                self.assertEqual([j["run"] for j in past], ["7d61"])
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
