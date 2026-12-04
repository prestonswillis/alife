"""Test suite for Learned Cellular Automata with Excitable-Media Interfaces (V1.0)."""

import os
import tempfile
import unittest

import torch

from excitable_ca.model import crop_port
from excitable_ca import (
    ExcitableMediaSimulator,
    InputEncoder,
    LearnedCAExcitableSystem,
    OutputDecoder,
    blob_from_model,
    evaluate_grid_generalization,
    evaluate_xor,
    gene_code_of_file,
    model_from_blob,
    sample_xor_batch,
    train_xor_job,
    xor_loss,
)


class ExcitableMediaPhysicsTests(unittest.TestCase):
    """Fixed excitable-media dynamics: resting, excitation, refractory, periodic BCs, channel independence."""

    def setUp(self):
        self.media = ExcitableMediaSimulator()
        self.encoder = InputEncoder(pulse_radius=1, pulse_amplitude=1.0)

    def test_media_has_zero_trainable_parameters(self):
        self.assertEqual(sum(p.numel() for p in self.media.parameters()), 0)

    def test_resting_state_is_stable_without_pulse(self):
        H = 32
        u = torch.zeros(1, 2, H, H)
        r = torch.zeros(1, 2, H, H)
        g = torch.full((1, 2, 4, H, H), 0.65)
        theta = torch.full((1, 2, H, H), 0.35)
        for _ in range(30):
            u, r = self.media.step_input(u, r, g, theta)
        self.assertLess(float(u.max()), 0.05)

    def test_pulse_propagates_with_refractory_tail_and_independent_channels(self):
        H = 32
        u = torch.zeros(1, 2, H, H)
        r = torch.zeros(1, 2, H, H)
        g = torch.full((1, 2, 4, H, H), 0.65)
        theta = torch.full((1, 2, H, H), 0.35)
        pulse = self.encoder.encode_single([1.0, 0.0], [(16, 16), (4, 4)], H)

        u, r = self.media.step_input(u, r, g, theta, pulse=pulse)
        self.assertGreater(float(u[0, 0, 16, 16]), 0.9)
        self.assertLess(float(u[0, 1].max()), 0.05)  # channel B strictly independent

        for _ in range(6):
            u, r = self.media.step_input(u, r, g, theta)

        # Center is now refractory (low u, elevated r) while outer ring is excited
        self.assertLess(float(u[0, 0, 16, 16]), 0.1)
        self.assertGreater(float(u[0, 0].max()), 0.85)
        self.assertLess(float(u[0, 1].max()), 0.05)

    def test_periodic_boundary_wraps_across_edges(self):
        H = 16
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        g = torch.full((1, 1, 4, H, H), 0.65)
        theta = torch.full((1, 1, H, H), 0.35)
        pulse = self.encoder.encode_single([1.0], [(0, 0)], H)

        u, r = self.media.step_input(u, r, g, theta, pulse=pulse)
        # Pulse at (0, 0) with radius 1 wraps to (H-1, H-1)
        self.assertGreater(float(u[0, 0, H - 1, H - 1]), 0.9)
        for _ in range(3):
            u, r = self.media.step_input(u, r, g, theta)
        self.assertGreater(float(u[0, 0, H - 4, 0]), 0.7)
        self.assertGreater(float(u[0, 0, 0, H - 4]), 0.7)

    def test_directional_conductance_and_threshold_control_propagation(self):
        H = 24
        # Allow rightward flow only: u_left flows into cell via g[:, :, 0]
        g = torch.zeros(1, 1, 4, H, H)
        g[:, :, 0] = 0.85  # left neighbor -> current cell (wave moves +x)
        theta = torch.full((1, 1, H, H), 0.35)
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        pulse = self.encoder.encode_single([1.0], [(12, 12)], H)

        u, r = self.media.step_input(u, r, g, theta, pulse=pulse)
        for _ in range(4):
            u, r = self.media.step_input(u, r, g, theta)
        self.assertGreater(float(u[0, 0, 12, 17]), 0.7)  # propagated right
        self.assertLess(float(u[0, 0, 12, 7]), 0.1)      # blocked left

        # High threshold blocks propagation completely
        u2 = torch.zeros(1, 1, H, H)
        r2 = torch.zeros(1, 1, H, H)
        g_iso = torch.full((1, 1, 4, H, H), 0.65)
        theta_high = torch.full((1, 1, H, H), 0.95)
        u2, r2 = self.media.step_input(u2, r2, g_iso, theta_high, pulse=pulse)
        for _ in range(4):
            u2, r2 = self.media.step_input(u2, r2, g_iso, theta_high)
        self.assertLess(float(u2[0, 0, 12, 17]), 0.1)

    def test_output_medium_activates_above_fixed_threshold(self):
        H = 24
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        drive_low = torch.full((1, 1, H, H), 0.05)
        for _ in range(10):
            u, r = self.media.step_output(u, r, drive_low)
        self.assertLess(float(u.max()), 0.05)

        drive_pulse = torch.full((1, 1, H, H), 0.05)
        drive_pulse[0, 0, 11:14, 11:14] = 0.90
        u, r = self.media.step_output(u, r, drive_pulse)
        self.assertGreater(float(u[0, 0, 12, 12]), 0.85)
        # Wave propagates on output medium after drive turns off
        for _ in range(4):
            u, r = self.media.step_output(u, r, drive_low)
        self.assertGreater(float(u.max()), 0.7)


class ExperimentalIntegrityTests(unittest.TestCase):
    """Spec Section 14: no coordinates, no position-specific params, no global pooling, periodic translation equivariance."""

    def test_exact_periodic_translation_equivariance(self):
        torch.manual_seed(7)
        model = LearnedCAExcitableSystem(hidden_dim=16, mlp_dim=32, unroll_steps=8, use_checkpoint=False)
        model.eval()
        H = 24
        bits = torch.tensor([[1.0, 1.0]])
        pos1 = torch.tensor([[[5, 7], [18, 20]]])
        port1 = torch.tensor([[3, 4]])
        dy, dx = 9, 13
        pos2 = torch.stack([(pos1[..., 0] + dy) % H, (pos1[..., 1] + dx) % H], dim=-1)
        port2 = torch.tensor([[(3 + dy) % H, (4 + dx) % H]])

        with torch.no_grad():
            out1 = model(bits, pos1, port_positions=port1, grid_size=H, steps=8)
            out2 = model(bits, pos2, port_positions=port2, grid_size=H, steps=8)

        for key in ("u_in", "r_in", "h", "u_out", "r_out"):
            shifted = torch.roll(out1["final_state"][key], shifts=(dy, dx), dims=(-2, -1))
            self.assertTrue(
                torch.allclose(shifted, out2["final_state"][key], atol=1e-5),
                f"Translation equivariance violated for {key}",
            )
        self.assertAlmostEqual(float(out1["logits"]), float(out2["logits"]), places=5)

    def test_hidden_ca_is_strictly_3x3_circular_local(self):
        model = LearnedCAExcitableSystem(hidden_dim=16, mlp_dim=32)
        in_ch = model.hidden_dim + model.n_in
        self.assertEqual(model.hidden_ca.perception.kernel_size, (1, 1))
        self.assertEqual(model.hidden_ca.perception.in_channels, 3 * in_ch)
        self.assertFalse(model.out_gen.head.bias.requires_grad)
        self.assertAlmostEqual(float(model.out_gen.head.bias), -3.0, places=5)
        self.assertEqual(model.hidden_ca.mlp1.kernel_size, (1, 1))
        self.assertEqual(model.hidden_ca.mlp2.kernel_size, (1, 1))
        self.assertEqual(model.out_gen.head.kernel_size, (1, 1))
        self.assertEqual(float(model.hidden_ca.mlp2.weight.abs().max()), 0.0)
        self.assertIsNone(model.hidden_ca.perception.bias)
        self.assertIsNone(model.hidden_ca.mlp1.bias)
        self.assertIsNone(model.hidden_ca.mlp2.bias)
        alpha = model.hidden_ca.channel_decay()
        self.assertEqual(tuple(alpha.shape), (1, model.hidden_dim, 1, 1))
        self.assertTrue(
            torch.allclose(alpha, torch.full_like(alpha, model.hidden_ca.decay_init_alpha), atol=1e-6)
        )
        self.assertFalse(hasattr(model, "prop_gen"))
        self.assertAlmostEqual(model.wave_g, 0.65)
        self.assertAlmostEqual(model.wave_theta, 0.50)

    def test_sobel_is_silent_on_flat_fields_and_output_reads_h_directly(self):
        from excitable_ca.model import _circular_depthwise, _sobel_kernels

        field = torch.full((1, 2, 16, 16), 0.4)
        sobel_x, sobel_y = _sobel_kernels(field.device, field.dtype)
        self.assertLess(float(_circular_depthwise(field, sobel_x).abs().max()), 1e-6)
        self.assertLess(float(_circular_depthwise(field, sobel_y).abs().max()), 1e-6)
        ramp = torch.zeros(1, 1, 16, 16)
        ramp[0, 0, :, 8:] = 1.0
        grad_x = _circular_depthwise(ramp, sobel_x)
        self.assertGreater(float(grad_x[0, 0, 8, 8]), 0.2)
        self.assertLess(float(grad_x[0, 0, 8, 3].abs()), 1e-5)

        head = LearnedCAExcitableSystem(hidden_dim=4, mlp_dim=8).out_gen
        head.eval()
        zeros = torch.zeros((1, 4, 12, 12))
        flat = torch.full((1, 4, 12, 12), 1.7)
        with torch.no_grad():
            drive_zero = head(zeros)
            drive_flat = head(flat)
        resting = float(torch.sigmoid(head.head.bias.detach()).mean())
        self.assertTrue(torch.allclose(drive_zero, torch.full_like(drive_zero, resting), atol=1e-5))
        self.assertGreater(float((drive_flat - resting).abs().max()), 1e-3)

    def test_control_box_pulse_dies(self):
        """The fixed medium still dies at the corner of the old control box."""
        torch.manual_seed(0)
        H = 48
        media = ExcitableMediaSimulator()
        g = torch.full((1, 1, 4, H, H), 0.78)
        theta = torch.full((1, 1, H, H), 0.35)
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        for _ in range(40):
            u, r = media.step_input(u, r, g, theta)
        self.assertLess(float(u.max()), 0.05)

        pulse = InputEncoder(pulse_radius=1).encode_single([1.0], [(H // 2, H // 2)], H)
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        peak = 0
        died = False
        for t in range(80):
            u, r = media.step_input(u, r, g, theta, pulse=pulse if t == 0 else None)
            hot = int((u > 0.5).sum())
            peak = max(peak, hot)
            if t > 8 and hot == 0:
                died = True
                break
        self.assertTrue(died, "pulse at the corner of the control box never died")
        self.assertLess(peak, H * H)
        self.assertGreater(peak, 20)

    def test_resting_wave_crosses_a_64_grid_and_goes_dark(self):
        """Fixed g=0.65, theta=0.50 sends one pulse across the torus and then extinguishes."""
        H = 64
        media = ExcitableMediaSimulator()
        g = torch.full((1, 1, 4, H, H), 0.65)
        theta = torch.full((1, 1, H, H), 0.50)
        pulse = InputEncoder(pulse_radius=1).encode_single([1.0], [(8, 8)], H)
        u = torch.zeros(1, 1, H, H)
        r = torch.zeros(1, 1, H, H)
        ys = torch.arange(H)
        xs = torch.arange(H)
        dy = torch.minimum((ys - 8).abs(), H - (ys - 8).abs())[:, None]
        dx = torch.minimum((xs - 8).abs(), H - (xs - 8).abs())[None, :]
        dist = torch.maximum(dy, dx)
        far = dist >= 31
        hit_far = False
        for t in range(70):
            u, r = media.step_input(u, r, g, theta, pulse=pulse if t == 0 else None)
            if bool(((u[0, 0] > 0.5) & far).any()):
                hit_far = True
        self.assertTrue(hit_far)
        self.assertLess(float(u.max()), 0.05)

    def test_blank_grid_stays_zero_and_decay_is_per_channel(self):
        """No hidden bias: a zero neighborhood writes zero. Each channel has its own alpha."""
        fresh = LearnedCAExcitableSystem(hidden_dim=8, mlp_dim=16, use_checkpoint=False)
        fresh.eval()
        with torch.no_grad():
            state = fresh.init_state(1, 16)
            for _ in range(64):
                state, _ = fresh.step_state(state)
            self.assertLess(float(state["h"].abs().max()), 1e-6)

            h = torch.zeros(1, 8, 16, 16)
            h[0, 0, 4, 4] = 1.0
            h[0, 1, 4, 4] = 1.0
            half = float(torch.log(torch.expm1(torch.tensor(0.5))))
            hold = float(torch.log(torch.expm1(torch.tensor(1e-4))))
            fresh.hidden_ca.decay_raw.fill_(hold)
            fresh.hidden_ca.decay_raw[0, 0, 0, 0] = half
            marks = torch.zeros(1, 2, 16, 16)
            held = h
            for _ in range(8):
                held = fresh.hidden_ca(held, marks)
            self.assertLess(float(held[0, 0, 4, 4]), 0.01)
            self.assertGreater(float(held[0, 1, 4, 4]), 0.99)


class DecodingAndAblationTests(unittest.TestCase):
    """Spec Sections 8 & 11: position-invariant decoding, multi-output, grid generalization, ablations."""

    def test_decoder_is_position_and_grid_size_invariant(self):
        decoder = OutputDecoder()
        scores = []
        for H in (32, 64, 96):
            trace = torch.zeros(1, 16, 1, H, H)
            trace[0, 10:14, 0, H // 3, (2 * H) // 3] = 0.95
            dec = decoder.decode(trace)
            self.assertEqual(float(dec["active"].item()), 1.0)
            self.assertEqual(int(dec["latency"].item()), 10)
            scores.append(float(dec["smooth_peak"].item()))
        # Repeated active ticks collapse to one logical 1 and score stays high across grid sizes
        for s in scores:
            self.assertGreater(s, 0.85)

    def test_score_reads_the_port_neighborhood_and_the_wave_is_not_a_mark(self):
        torch.manual_seed(0)
        model = LearnedCAExcitableSystem(hidden_dim=8, mlp_dim=16, unroll_steps=8, use_checkpoint=False)
        model.eval()
        H = 16
        bits = torch.tensor([[1.0, 0.0]])
        pos = torch.tensor([[[2, 2], [12, 12]]])
        port = torch.tensor([[5, 6]])
        with torch.no_grad():
            out = model(bits, pos, port_positions=port, grid_size=H, steps=8)
        self.assertNotIn("port", out["final_state"])
        wave = out["final_state"]["u_in"]
        self.assertEqual(tuple(wave.shape[1:]), (2, H, H))
        self.assertGreater(int((wave[0, 0] > 0.5).sum()), 1)
        self.assertLess(float(wave[0, 1].max()), 0.05)

        trace = torch.zeros(1, 8, 1, H, H)
        trace[0, 7, 0, 12, 12] = 1.0
        far = model.decoder.decode(crop_port(trace, port))
        trace[0, 7, 0, 5, 6] = 1.0
        near = model.decoder.decode(crop_port(trace, port))
        self.assertLess(float(far["hard_peak"]), 0.01)
        self.assertGreater(float(near["hard_peak"]), 0.9)

    def test_grid_size_generalization_and_multi_output(self):
        torch.manual_seed(0)
        xor_model = LearnedCAExcitableSystem(hidden_dim=16, mlp_dim=32, unroll_steps=8)
        results = evaluate_grid_generalization(xor_model, grid_sizes=(16, 32, 48), n=4)
        self.assertEqual(set(results.keys()), {16, 32, 48})
        for g, m in results.items():
            self.assertTrue(0.0 <= m["acc"] <= 1.0)

        # Experiment D (XOR + AND) and Experiment E (2-bit adder)
        adder = LearnedCAExcitableSystem(
            input_names=("A0", "A1", "B0", "B1"),
            output_names=("S0", "S1", "C2"),
            hidden_dim=16,
            mlp_dim=32,
            unroll_steps=6,
        )
        bits = torch.randint(0, 2, (2, 4)).float()
        pos = InputEncoder.sample_positions(2, 4, 24)
        out = adder(bits, pos, grid_size=24, steps=6)
        self.assertEqual(tuple(out["logits"].shape), (2, 3))

    def test_experiment_f_ablations_all_pass_gradients(self):
        configs = [
            dict(learn_directional=False, learn_threshold=False),
            dict(learn_directional=True, learn_threshold=False),
            dict(learn_directional=True, learn_threshold=True),
            dict(learn_directional=True, learn_threshold=True, learn_refractory=True),
            dict(learn_directional=True, learn_threshold=True, direct_output=True),
        ]
        bits, targets, pos, port = sample_xor_batch(4, 24, seed=1)
        for cfg in configs:
            m = LearnedCAExcitableSystem(hidden_dim=8, mlp_dim=16, unroll_steps=6, **cfg)
            out = m(bits, pos, port_positions=port, grid_size=24, steps=6)
            loss, _ = xor_loss(out, targets)
            loss.backward()
            for name, p in m.named_parameters():
                if not p.requires_grad:
                    self.assertTrue(name.endswith("head.bias"), name)
                    continue
                self.assertIsNotNone(p.grad, f"Missing grad for {name} in {cfg}")
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite grad for {name} in {cfg}")


class TrainingAndViewerIntegrationTests(unittest.TestCase):
    """End-to-end XOR training job, checkpointing, and main.py viewer integration."""

    @classmethod
    def setUpClass(cls):
        import main
        cls.main = main

    def test_xor_job_trains_writes_status_and_roundtrips_checkpoint(self):
        updates = []
        with tempfile.TemporaryDirectory() as tmp:
            path = train_xor_job(
                grid_size=24,
                steps=1,
                batch_size=4,
                lr=1e-3,
                unroll_steps=6,
                hidden_dim=8,
                mlp_dim=16,
                eval_every=1,
                save_every=1,
                heldout_n=4,
                status_writer=lambda u: updates.append(dict(u)),
                save_dir=tmp,
                run_id="cafe",
                device=torch.device("cpu"),
            )
            self.assertIsNotNone(path)
            self.assertTrue(os.path.isfile(path))
            loaded = self.main.load_checkpoint(path)
            code = gene_code_of_file(path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        self.assertIsInstance(loaded, LearnedCAExcitableSystem)
        self.assertTrue(loaded.direct_output)
        self.assertEqual(blob["checkpoint_id"], "cafe-1")
        self.assertTrue(code.startswith("CA-"))
        self.assertEqual(updates[0]["status"], "running")
        self.assertEqual(updates[-1]["status"], "done")
        self.assertEqual(updates[1]["kind"], "xor")
        self.assertEqual(len(updates[1]["hist_row"]), 10)

    def test_viewer_simulation_manager_and_renderer_cutover(self):
        sim = self.main.Simulation(enable_debug=False, world_size=32)
        mgr = sim.manager
        self.assertEqual(mgr.world_size, 32)
        mgr.set_inputs(1, 0)
        mgr.set_input_position(0, 10, 12)
        mgr.set_input_position(1, 22, 20)
        mgr.begin_episode(randomize_pos=False)
        snap0 = mgr.snapshot_state()

        for _ in range(5):
            data = sim.update_simulation()
        self.assertEqual(data["tick"], 5)
        self.assertEqual(data["target"], 1.0)
        self.assertGreater(data["peak_a"], 0.9)
        self.assertLess(data["peak_b"], 0.05)

        # Snapshot restore
        mgr.restore_state(snap0)
        self.assertEqual(mgr.tick, 0)

        # Randomize positions & randomize_net
        mgr.randomize_positions(seed=123)
        self.assertEqual(len(mgr.input_positions), 2)
        self.assertEqual(len(mgr.port_position), 2)
        self.assertNotIn("port", mgr.state)
        self.assertIn("r_in", mgr.state)
        self.main.randomize_net(mgr.model, seed=42)

        # Renderer RGBA output across all layer toggles
        rend = self.main.Renderer(32)
        rend.input_view_enabled = True
        rend.output_view_enabled = True
        rend.hidden_view_enabled = True
        img = rend.render(data)
        self.assertEqual(tuple(img.shape), (4, 32, 32))
        self.assertTrue(torch.isfinite(img).all())

    def test_xor_verdict(self):
        v = self.main.xor_verdict
        self.assertEqual(v((1, 1, 1, 1))[0], "XOR solved")
        self.assertEqual(v((1, 1, 1, 0))[0], "OR: 11 still fires")
        self.assertEqual(v((1, 0, 0, 1))[0], "Y never fires on 1 input")
        self.assertEqual(v((0, 1, 1, 1))[0], "fires with no input")

    def test_middle_panel_clicks_every_button(self):
        renderer = self.main.Renderer(32)
        renderer._transport_hits = [
            (0, 0, 10, 10, "back"),
            (20, 0, 10, 10, "play"),
            (40, 0, 10, 10, "restart"),
        ]
        self.assertTrue(renderer.click_transport(22, 2))
        self.assertTrue(renderer.paused)
        self.assertTrue(renderer.click_transport(42, 2))
        self.assertTrue(renderer._restart)
        self.assertFalse(renderer.click_transport(100, 100))

    def test_watch_and_stop_belong_to_the_viewed_job(self):
        renderer = self.main.Renderer(8)
        renderer._live_jobs = lambda force=False: [
            {"path": "/a.json", "pid": 11, "run": "aaaa", "gen": 1, "total": 10, "source": "", "mtime": 1},
            {"path": "/b.json", "pid": 22, "run": "bbbb", "gen": 2, "total": 10, "source": "", "mtime": 2},
        ]
        renderer._load_train_panel = lambda: {"run": "bbbb", "status": "running"}
        self.assertEqual(renderer._viewed_running_job()["pid"], 22)
        renderer._lib_hits = [(0, 0, 10, 10, "stop", None), (20, 0, 10, 10, "watch", None)]
        self.assertTrue(renderer.click_library(2, 2))
        self.assertEqual(renderer._stop_pid, 22)
        self.assertTrue(renderer.click_library(22, 2))
        self.assertEqual(renderer._watch_run(), "bbbb")
        renderer._load_train_panel = lambda: {"run": "aaaa", "status": "running"}
        self.assertEqual(renderer._viewed_running_job()["pid"], 11)
        self.assertIsNone(renderer._watch_run())
        self.assertFalse(renderer.watching)
        renderer._load_train_panel = lambda: {"run": "aaaa", "status": "done"}
        self.assertIsNone(renderer._viewed_running_job())


if __name__ == "__main__":
    unittest.main()
