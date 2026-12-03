"""Regression tests for the fixed FitzHugh-Nagumo medium (excitable.py)."""

import unittest

import torch

import excitable as ex
import excitable_task as et
import impulse_test as it


class RestStateTests(unittest.TestCase):
    def test_rest_state_is_fixed_point(self):
        u, v = ex.rest_state()
        du = u - u ** 3 / 3.0 - v
        dv = ex.FHN_EPS * (u + ex.FHN_A - ex.FHN_B * v)
        self.assertAlmostEqual(du, 0.0, places=6)
        self.assertAlmostEqual(dv, 0.0, places=6)

    def test_uniform_rest_field_does_not_move(self):
        self.assertLess(it.rest_stability(ticks=200), 1e-6)


class LaplacianTests(unittest.TestCase):
    def test_no_flux_boundary_conserves_total(self):
        torch.manual_seed(0)
        u = torch.randn(16, 16)
        self.assertAlmostEqual(float(ex.laplacian(u).sum()), 0.0, places=4)

    def test_constant_field_has_zero_laplacian(self):
        u = torch.full((8, 8), 0.7)
        self.assertLess(float(ex.laplacian(u).abs().max()), 1e-6)


class ExcitabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sweep = {amp: (fired, peak) for amp, fired, peak, _ in it.threshold_sweep()}

    def test_subthreshold_impulse_does_not_fire(self):
        fired, _ = self.sweep[0.1]
        self.assertFalse(fired)

    def test_suprathreshold_impulse_fires(self):
        fired, _ = self.sweep[1.0]
        self.assertTrue(fired)

    def test_peak_is_stereotyped_above_threshold(self):
        # Above threshold, a larger impulse should not produce a larger pulse.
        _, peak_1 = self.sweep[1.0]
        _, peak_2 = self.sweep[2.0]
        self.assertLess(abs(peak_1 - peak_2), 0.2)

    def test_refractory_suppresses_early_second_pulse(self):
        counts = dict(it.refractory_check())
        self.assertEqual(counts[3], 1)
        self.assertEqual(counts[4], 1)

    def test_second_pulse_returns_after_recovery(self):
        counts = dict(it.refractory_check())
        self.assertEqual(counts[5], 2)
        self.assertEqual(counts[6], 2)


class ManagerIntegrationTests(unittest.TestCase):
    """The viewer sim can swap its learned CNN update for the fixed medium."""

    FIRE = 0.5  # normalized h0 level that counts as a pulse at the cathode

    @classmethod
    def setUpClass(cls):
        import main
        cls.main = main

    def _manager(self, excitable_on=True):
        om = self.main.CargoManager(24)
        om.set_excitable(excitable_on)
        return om

    def _first_fire_tick(self, drive_a, drive_b=0.0, ticks=120):
        om = self._manager()
        om.set_drive(drive_a, drive_b)
        for t in range(ticks):
            om.step()
            if om.read_cathode() > self.FIRE:
                return t
        return None

    def test_viewer_defaults_to_excitable(self):
        self.assertTrue(self.main.CargoManager(24).excitable)

    def test_rest_without_drive(self):
        om = self._manager()
        om.set_drive(0.0, 0.0)
        for _ in range(20):
            om.step()
        # h0 is the excitable activator u (rest = 0); h1 may hold the routing potential phi.
        self.assertLess(float(om.hidden_channels[0].abs().max()), 1e-4)

    def test_positive_drive_fires_cathode(self):
        self.assertIsNotNone(self._first_fire_tick(0.6))

    def test_negative_drive_stays_silent(self):
        self.assertIsNone(self._first_fire_tick(-0.6))

    def test_stronger_drive_arrives_earlier(self):
        weak = self._first_fire_tick(0.2)
        strong = self._first_fire_tick(0.6)
        self.assertIsNotNone(weak)
        self.assertIsNotNone(strong)
        self.assertLess(strong, weak)

    def test_toggle_resets_field(self):
        om = self._manager()
        om.set_drive(0.6, 0.0)
        for _ in range(30):
            om.step()
        self.assertGreater(float(om.hidden_channels.abs().max()), 0.1)
        om.set_excitable(False)
        self.assertEqual(float(om.hidden_channels.abs().max()), 0.0)
        self.assertFalse(om.excitable)


class InformationTaskTests(unittest.TestCase):
    """The information measurement and its controls (excitable_task.py)."""

    def test_mutual_information_of_identical_labels_is_entropy(self):
        xs = [0, 1, 2, 3] * 25
        self.assertAlmostEqual(et.mutual_information(xs, xs), 2.0, places=6)

    def test_mutual_information_of_independent_labels_is_zero(self):
        xs = [0, 1] * 50
        ys = [0, 0, 1, 1] * 25
        self.assertAlmostEqual(et.mutual_information(xs, ys), 0.0, places=6)

    def test_negative_drives_stay_silent(self):
        self.assertEqual(et.trial_arrival(-0.6, -0.6), et.SILENT)

    def test_mixed_pair_arrives_with_its_larger_input(self):
        # max-like: (0.6, -0.6) should arrive when (0.6, 0) does, not when the sum would.
        self.assertLessEqual(abs(et.trial_arrival(0.6, -0.6) - et.trial_arrival(0.6, 0.0)), 2)

    def test_cathode_responds_to_the_stronger_input_only(self):
        self.assertLessEqual(abs(et.trial_arrival(0.2, 0.4) - et.trial_arrival(0.4, 0.0)), 3)

    def test_max_bin_stays_in_range(self):
        self.assertEqual(et.max_bin(-0.6), 0)
        self.assertEqual(et.max_bin(0.6), int(round(1.2 / et.MAX_BIN_WIDTH)) - 1)


class ExcitableMuxTests(unittest.TestCase):
    """Gradient-steered, smoothly gated 1-to-2 packet multiplexer (excitable_mux.py)."""

    @classmethod
    def setUpClass(cls):
        import main
        import excitable_mux as mux
        cls.main = main
        cls.mux = mux
        cls.layout = mux.mux_layout(24)

    def test_preview_track_routes_downhill_and_blocks_uphill(self):
        lay = self.layout
        phi = self.mux.preview_phi(lay, +0.5)
        u, v = ex.rest_field(24)
        stim = ex.point_stimulus(24, 1.5, lay["source"], radius=2)
        c1_max, c2_max = -9.0, -9.0
        for t in range(12):
            u, v = ex.step_guided(u, v, phi, stim if t < 1 else None)
            c1_max = max(c1_max, float(u[lay["c1"]]))
            c2_max = max(c2_max, float(u[lay["c2"]]))
        self.assertGreater(c1_max, 0.5)
        self.assertLess(c2_max, -1.0)

        # Uphill from C1 toward source should be blocked.
        u, v = ex.rest_field(24)
        stim_rev = ex.point_stimulus(24, 1.5, lay["c1"], radius=2)
        src_max = -9.0
        for t in range(12):
            u, v = ex.step_guided(u, v, phi, stim_rev if t < 1 else None)
            src_max = max(src_max, float(u[lay["source"]]))
        self.assertLess(src_max, -1.0)

    def test_select_negative_routes_to_c2(self):
        lay = self.layout
        phi = self.mux.preview_phi(lay, -0.5)
        u, v = ex.rest_field(24)
        stim = ex.point_stimulus(24, 1.5, lay["source"], radius=2)
        c1_max, c2_max = -9.0, -9.0
        for t in range(12):
            u, v = ex.step_guided(u, v, phi, stim if t < 1 else None)
            c1_max = max(c1_max, float(u[lay["c1"]]))
            c2_max = max(c2_max, float(u[lay["c2"]]))
        self.assertLess(c1_max, -1.0)
        self.assertGreater(c2_max, 0.5)

    def test_all_mux_parameters_receive_finite_nonzero_gradients(self):
        torch.manual_seed(0)
        model = self.mux.ExcitableMux(self.layout, horizon=14)
        # Physics parameters are fixed constants (not trainable Parameters).
        param_names = [n for n, _ in model.named_parameters()]
        self.assertEqual(
            set(param_names),
            {"phi_conv1.weight", "phi_conv1.bias", "phi_conv2.weight", "phi_conv2.bias"},
        )
        pairs = self.mux.sample_quadrant_pairs(8, seed=0)
        a = torch.tensor([p[0] for p in pairs])
        s = torch.tensor([p[1] for p in pairs])
        c1, c2, phi, src = model(a, s)
        loss, _ = self.mux.mux_loss(c1, c2, phi, a, s, src_trace=src)
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, f"missing grad for {name}")
            self.assertTrue(torch.isfinite(p.grad).all(), f"non-finite grad for {name}")
            self.assertGreater(float(p.grad.abs().sum()), 0.0, f"zero grad for {name}")

    def test_causal_loss_prefers_delayed_source_copy_over_single_pulse(self):
        # Source fires 3 pulses; a shifted copy beats a one-pulse-and-die trace regardless of lag.
        T = 22
        rest = -1.2
        src = torch.full((2, T), rest)
        for t in (1, 6, 11, 16):
            src[:, t] = 1.5
        delayed = torch.full((2, T), rest)
        for t in (1, 6, 11, 16):
            if t + 5 < T:
                delayed[:, t + 5] = 1.5
        one_pulse = torch.full((2, T), rest)
        one_pulse[:, 6] = 1.5
        silent = torch.full((2, T), rest)
        a = torch.tensor([0.4, 0.4])
        s = torch.tensor([0.4, 0.4])
        phi = torch.zeros(2, 24, 24)
        _, bce_copy = self.mux.mux_loss(delayed, silent, phi, a, s, src_trace=src)
        _, bce_once = self.mux.mux_loss(one_pulse, silent, phi, a, s, src_trace=src)
        self.assertLess(float(bce_copy), float(bce_once) - 0.1)

    def test_mux_checkpoint_roundtrip_and_gene_code(self):
        import os
        import tempfile
        model = self.mux.ExcitableMux(self.layout, horizon=12)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cnn_field_cafe_gen1_0.750000.pt")
            torch.save(self.mux.blob_from_model(model), path)
            loaded = self.main.load_cnn_checkpoint(path)
            from es_hyperneat import gene_code_of_file
            code = gene_code_of_file(path)
        self.assertIsInstance(loaded, self.mux.ExcitableMux)
        self.assertTrue(code.startswith("M-"))
        self.assertAlmostEqual(float(loaded.gate_thresh), float(model.gate_thresh), places=6)

    def test_mux_job_writes_status_and_checkpoint(self):
        import os
        import tempfile
        updates = []
        with tempfile.TemporaryDirectory() as tmp:
            path = self.mux.train_mux_job(
                layout=self.layout, steps=1, batch=4, lr=3e-3, horizon=8,
                heldout_n=8, status_writer=lambda u, path=None: updates.append(dict(u)),
                save_dir=tmp, run_id="c0de",
            )
            self.assertTrue(os.path.isfile(path))
            names = os.listdir(tmp)
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r"^cnn_field_c0de_gen1_[-\d.]+\.pt$")
        self.assertEqual(updates[0]["status"], "running")
        self.assertEqual(updates[-1]["status"], "done")

    def test_viewer_places_two_cathodes_and_routes_packets(self):
        sim = self.main.Simulation(world_size=24)
        om = sim.organism_manager
        self.assertEqual(int(om.cathode_mask.sum().item()), 2)
        om.set_drive(0.5, 0.4)
        peak_target = 0.0
        for _ in range(6):
            data = sim.update_simulation()
            peak_target = max(peak_target, data["target"])
        self.assertGreater(peak_target, 0.2)
        self.assertLessEqual(peak_target, 0.5)
        self.assertGreater(float(om.hidden_channels[1].abs().max()), 0.1)  # h1 displays phi


class ExcitableCutoverTests(unittest.TestCase):
    """Training jobs, checkpoints, and the viewer all use the excitable medium."""

    @classmethod
    def setUpClass(cls):
        import main
        import excitable_train as et_train
        cls.main = main
        cls.train = et_train
        cls.layout = main._excitable_layout(24)

    def _model(self, mode="both"):
        return self.train.ExcitableReadout(
            mode, layout=self.layout, horizon=60, stim_ticks=60, init_offset=0.0, init_gain=4.0,
        )

    def test_layout_matches_the_viewer_ports(self):
        om = self.main.CargoManager(24)
        om.place_adder_ports()
        (ax, ay), (bx, by) = om.anode_xy
        cx, cy = om.cathode_xy
        self.assertEqual(self.layout["anodes"], [(ay, ax), (by, bx)])
        self.assertEqual(self.layout["cathode"], (cy, cx))

    def test_checkpoint_roundtrip_through_the_viewer_loader(self):
        import os
        import tempfile
        model = self._model()
        with torch.no_grad():
            model.offset.add_(0.3)
            model.readout.weight.normal_()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cnn_field_beef_gen1_0.500000.pt")
            torch.save(self.train.blob_from_model(model), path)
            loaded = self.main.load_cnn_checkpoint(path)
            from es_hyperneat import gene_code_of_file
            code = gene_code_of_file(path)
        self.assertIsInstance(loaded, self.train.ExcitableReadout)
        self.assertTrue(torch.allclose(loaded.offset, model.offset))
        self.assertTrue(torch.allclose(loaded.readout.weight, model.readout.weight))
        self.assertEqual(loaded.layout, model.layout)
        self.assertTrue(code.startswith("X-"))

    def test_loading_a_checkpoint_sets_the_managers_trained_inputs(self):
        om = self.main.CargoManager(24)
        model = self._model()
        with torch.no_grad():
            model.offset.copy_(torch.tensor([0.5, -0.5]))
            model.gain.copy_(torch.tensor([2.0, 3.0]))
        om.cargo_cnn = model
        om.set_drive(0.2, 0.4)
        stim = om._excitable_stimulus()
        (ax, ay), (bx, by) = om.anode_xy
        self.assertAlmostEqual(float(stim[ay, ax]), 0.5 + 2.0 * 0.2, places=5)
        self.assertAlmostEqual(float(stim[by, bx]), -0.5 + 3.0 * 0.4, places=5)

    def test_single_input_model_only_drives_its_own_anode(self):
        om = self.main.CargoManager(24)
        om.cargo_cnn = self._model("a")
        om.set_drive(0.5, 0.5)
        stim = om._excitable_stimulus()
        (ax, ay), (bx, by) = om.anode_xy
        self.assertGreater(float(stim[ay, ax]), 0.0)
        self.assertEqual(float(stim[by, bx]), 0.0)

    def test_default_inputs_match_the_config_gain(self):
        om = self.main.CargoManager(24)
        om.set_drive(0.25, -0.25)
        stim = om._excitable_stimulus()
        (ax, ay), (bx, by) = om.anode_xy
        gain = self.main.EXCITABLE_INPUT_GAIN
        self.assertAlmostEqual(float(stim[ay, ax]), gain * 0.25, places=5)
        self.assertAlmostEqual(float(stim[by, bx]), -gain * 0.25, places=5)

    def test_frame_target_is_max_and_cathode_is_decoded_with_a_checkpoint(self):
        prev_mux = self.main.EXCITABLE_MUX
        self.main.EXCITABLE_MUX = False
        try:
            sim = self.main.Simulation(world_size=24)
            om = sim.organism_manager
            om.cargo_cnn = self._model()
            om.set_drive(0.3, -0.2)
            data = sim.frame()
            self.assertAlmostEqual(data["target"], 0.3, places=6)
            centers = [self.train.bin_center(k) for k in range(self.train.N_BINS)]
            self.assertTrue(any(abs(data["cathode"] - c) < 1e-6 for c in centers))
            self.assertAlmostEqual(data["rmsd"], abs(data["cathode"] - 0.3), places=6)
            self.assertIsNone(data["cnn"])
        finally:
            self.main.EXCITABLE_MUX = prev_mux

    def test_frame_target_is_max_without_a_checkpoint(self):
        prev_mux = self.main.EXCITABLE_MUX
        self.main.EXCITABLE_MUX = False
        try:
            sim = self.main.Simulation(world_size=24)
            sim.organism_manager.set_drive(-0.1, 0.4)
            self.assertAlmostEqual(sim.frame()["target"], 0.4, places=6)
        finally:
            self.main.EXCITABLE_MUX = prev_mux

    def test_decoded_max_is_cached_per_drive_pair(self):
        om = self.main.CargoManager(24)
        om.cargo_cnn = self._model()
        first = om.decoded_max(0.1, 0.2)
        self.assertIn((0.1, 0.2), om._decode_cache)
        self.assertEqual(om.decoded_max(0.1, 0.2), first)

    def test_loading_a_learned_cnn_clears_the_trained_inputs(self):
        om = self.main.CargoManager(24)
        om.cargo_cnn = self._model()
        self.assertIsNotNone(om.excitable_model)
        om.cargo_cnn = self.main.CargoCNN(self.main.device)
        self.assertIsNone(om.excitable_model)

    def test_job_writes_viewer_status_and_checkpoints(self):
        import os
        import re
        import tempfile
        updates = []

        def writer(update, path=None):
            updates.append(dict(update))

        with tempfile.TemporaryDirectory() as tmp:
            path = self.train.train_job(
                self.layout, steps=1, batch=2, lr=1e-2, horizon=60, init_gain=4.0,
                heldout_n=4, transfer_layouts=[self.main._excitable_layout(24, 5)],
                status_writer=writer, save_dir=tmp, run_id="ab12",
            )
            names = os.listdir(tmp)
            self.assertTrue(os.path.isfile(path))
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r"^cnn_field_ab12_gen1_[-\d.]+\.pt$")
        self.assertEqual(updates[0]["status"], "running")
        self.assertEqual(updates[0]["gen"], 0)
        rows = [u["hist_row"] for u in updates if "hist_row" in u]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], 1)
        self.assertEqual(len(rows[0]), 6)
        self.assertEqual(updates[-1]["status"], "done")

    def test_training_dispatch_follows_the_medium_flag(self):
        import inspect
        source = inspect.getsource(self.main.main)
        self.assertIn("train_excitable_job", source)
        self.assertTrue(self.main.EXCITABLE_MEDIUM)


class TrainableMediumTests(unittest.TestCase):
    """The trainable wrapper (excitable_train.py) matches the task and passes gradients."""

    @classmethod
    def setUpClass(cls):
        import excitable_train as et_train
        cls.train = et_train

    def test_batched_laplacian_matches_single_fields(self):
        torch.manual_seed(0)
        batch = torch.randn(3, 16, 16)
        together = ex.laplacian(batch)
        for i in range(3):
            self.assertTrue(torch.allclose(together[i], ex.laplacian(batch[i]), atol=1e-6))

    def test_trace_first_crossing_matches_task_trial(self):
        model = self.train.ExcitableReadout("both")
        a, b = 0.4, -0.2
        with torch.no_grad():
            trace = model.cathode_trace(torch.tensor([a]), torch.tensor([b]))[0]
        arrival = None
        for t in range(1, trace.shape[0]):
            if float(trace[t - 1]) <= 0.0 < float(trace[t]):
                arrival = t
                break
        self.assertEqual(arrival, et.trial_arrival(a, b))

    def test_gradients_reach_gains_and_readout(self):
        model = self.train.ExcitableReadout("both")
        a = torch.tensor([0.5, 0.6, -0.3, 0.2])
        b = torch.tensor([0.4, -0.5, 0.6, 0.1])
        labels = self.train._labels(list(zip(a.tolist(), b.tolist())))
        loss = torch.nn.functional.cross_entropy(model(a, b), labels)
        loss.backward()
        self.assertTrue(torch.isfinite(model.readout.weight.grad).all())
        self.assertGreater(float(model.readout.weight.grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(model.gain.grad).all())
        self.assertTrue(torch.isfinite(model.offset.grad).all())

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.train.ExcitableReadout("max")


if __name__ == "__main__":
    unittest.main()
