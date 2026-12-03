"""Cargo-lattice experiment: full live grid, binary cargo routing, no energy/growth."""
import numpy as np
import torch
import time
import re
import uuid
import random
import os
import sys
import signal
import subprocess
import glob
import json
import shutil
import math
import multiprocessing
import gc
import argparse

from config import *
from gpu_handler import GPUHandler
from logger import Logger
from input_handler import InputHandler
from Grapher import Grapher
import oriented_conv
import excitable
import excitable_train
import excitable_mux

import OpenGL.GL as gl
import OpenGL.GLUT as glut
from OpenGL.GL import *
from OpenGL.GLUT import *

gpu_handler = GPUHandler()
device = gpu_handler.get_device()

current_best_cnn = None
replay_mode = False

# Viewer medium: False = learned CargoCNN update, True = fixed excitable medium.
# Module-level so the choice survives a new Simulation (map switch, reload).
_MEDIUM = {"excitable": bool(EXCITABLE_MEDIUM)}


class BasicCPPN(torch.nn.Module):
    """Compositional Pattern-Producing Network for CNN kernel weights."""
    N_INPUTS = 5

    def __init__(self, device, n_outputs=1):
        super().__init__()
        self.device = device
        self.fc1 = torch.nn.Linear(self.N_INPUTS, 16, device=device)
        self.fc2 = torch.nn.Linear(16, 16, device=device)
        self.fc3 = torch.nn.Linear(16, n_outputs, device=device)
        self.to(device)
        if CPPN_DISCRETE:
            self.randomize_discrete()

    @staticmethod
    def _disc_levels(device):
        return torch.tensor(CPPN_DISC_VALUES, dtype=torch.float32, device=device)

    def randomize_discrete(self):
        """Init every CPPN param uniformly from CPPN_DISC_VALUES."""
        levels = self._disc_levels(self.device)
        n = levels.numel()
        with torch.no_grad():
            for p in self.parameters():
                idx = torch.randint(0, n, p.shape, device=self.device)
                p.copy_(levels[idx])

    def quantize_parameters(self):
        """Snap params to nearest discrete level (no-op if continuous)."""
        if not CPPN_DISCRETE:
            return
        levels = self._disc_levels(self.device)
        with torch.no_grad():
            for p in self.parameters():
                # nearest alphabet symbol
                idx = (p.unsqueeze(-1) - levels).abs().argmin(dim=-1)
                p.copy_(levels[idx])

    @staticmethod
    def act1(z):
        return torch.sin(z)

    @staticmethod
    def act2(z):
        return torch.exp(-z.square())

    def forward(self, coords):
        x = self.act1(self.fc1(coords))
        x = self.act2(self.fc2(x))
        return self.fc3(x)

    def _select_heads(self, out, idx):
        if idx is None:
            return out[:, 0]
        return out.gather(1, idx.unsqueeze(1)).squeeze(1)

    @staticmethod
    def _norm(i, n):
        return (i / (n - 1)) * 2 - 1 if n > 1 else 0.0

    def coord_rows(self, in_channels, out_channels, kernel_size, out_xy=None, out_ids=None):
        n_ids = out_channels if out_ids is None else max(out_ids) + 1
        rows = []
        for out_ch in range(out_channels):
            ox, oy = (0.0, 0.0) if out_xy is None else out_xy[out_ch]
            out_norm = self._norm(out_ch if out_ids is None else out_ids[out_ch], n_ids)
            for in_ch in range(in_channels):
                in_norm = self._norm(in_ch, in_channels)
                for ky in range(kernel_size):
                    for kx in range(kernel_size):
                        x = self._norm(kx, kernel_size) + ox
                        y = self._norm(ky, kernel_size) + oy
                        rows.append([x, y, (x * x + y * y) ** 0.5, in_norm, out_norm])
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def generate_conv_weights(self, in_channels, out_channels, kernel_size, heads=None, in_heads=None,
                              out_xy=None, out_ids=None):
        if heads is not None and in_heads is not None:
            raise ValueError("pass heads or in_heads, not both")
        coords = self.coord_rows(in_channels, out_channels, kernel_size, out_xy, out_ids)
        taps = kernel_size * kernel_size
        idx = None
        if heads is not None:
            idx = torch.tensor(heads, dtype=torch.long, device=self.device).repeat_interleave(in_channels * taps)
        elif in_heads is not None:
            idx = torch.tensor(in_heads, dtype=torch.long, device=self.device).repeat_interleave(taps).repeat(out_channels)
        weights_flat = self._select_heads(self.forward(coords), idx)
        return weights_flat.view(out_channels, in_channels, kernel_size, kernel_size)

    def generate_bias(self, out_channels, heads=None, out_xy=None, out_ids=None):
        coords = self.coord_rows(1, out_channels, 1, out_xy, out_ids)
        idx = None if heads is None else torch.tensor(heads, dtype=torch.long, device=self.device)
        return self._select_heads(self.forward(coords), idx)


class CargoCNN(torch.nn.Module):
    """Oriented CNN: anode mask / anode value / cathode mask / field → field (tanh).

    The anode value is clamped every tick. The cathode mask marks where the
    field is read. Nothing climbs the field.
    """
    # E, SE, S, SW, W, NW, N, NE in 3×3 (ci, cj)
    _RING_CIJ = [(1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]
    _RING_DYDX = [(ci - 1, cj - 1) for ci, cj in _RING_CIJ]

    IN_CHANNELS = 3 + HIDDEN_CHANNELS  # anode mask, anode value, cathode mask, field
    OUT_CHANNELS = HIDDEN_CHANNELS  # continuous field only

    HEAD_CONV1_BIAS = 0
    CONV1_IN_HEADS = list(range(1, 1 + IN_CHANNELS))
    HEAD_HIDDEN0 = 1 + IN_CHANNELS
    CPPN_HEADS = HEAD_HIDDEN0 + HIDDEN_CHANNELS
    CONV2_HEADS = list(range(HEAD_HIDDEN0, HEAD_HIDDEN0 + HIDDEN_CHANNELS))
    CONV2_OUT_XY = [(0.0, 0.0)] * HIDDEN_CHANNELS
    CONV2_OUT_IDS = list(range(HIDDEN_CHANNELS))

    @staticmethod
    def _make_bucket_offsets(device):
        offsets = torch.zeros(8, 8, 2, dtype=torch.long, device=device)
        for k in range(8):
            for l in range(8):
                ci, cj = CargoCNN._RING_CIJ[(l + k) % 8]
                offsets[k, l, 0] = ci - 1
                offsets[k, l, 1] = cj - 1
        return offsets

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.register_buffer('_bucket_offsets', self._make_bucket_offsets(device), persistent=False)
        self.cppn = BasicCPPN(device, n_outputs=self.CPPN_HEADS)
        self.conv1 = torch.nn.Conv2d(self.IN_CHANNELS, 32, kernel_size=3, stride=1, padding=0, device=device)
        self.conv2 = torch.nn.Conv2d(32, self.OUT_CHANNELS, kernel_size=1, device=device)
        if CPPN_ENABLED:
            self.regenerate_from_cppn()
        else:
            for param in self.cppn.parameters():
                param.requires_grad_(False)
            self.init_conv_without_cppn()
        self.to(device)

    def init_conv_without_cppn(self, scale=0.10):
        """Zero-bias random residual conv so the field starts calm and centered at 0."""
        with torch.no_grad():
            self.conv1.weight.normal_(0.0, float(scale))
            if self.conv1.bias is not None:
                self.conv1.bias.zero_()
            self.conv2.weight.normal_(0.0, 0.5 * float(scale))
            if self.conv2.bias is not None:
                self.conv2.bias.zero_()

    def regenerate_from_cppn(self):
        self.conv1.weight.data = self.cppn.generate_conv_weights(
            self.IN_CHANNELS, 32, 3, in_heads=self.CONV1_IN_HEADS
        )
        self.conv1.bias.data = self.cppn.generate_bias(32, heads=[self.HEAD_CONV1_BIAS] * 32)
        conv2_pos = dict(heads=self.CONV2_HEADS, out_xy=self.CONV2_OUT_XY, out_ids=self.CONV2_OUT_IDS)
        self.conv2.weight.data = self.cppn.generate_conv_weights(32, self.OUT_CHANNELS, 1, **conv2_pos)
        self.conv2.bias.data = self.cppn.generate_bias(self.OUT_CHANNELS, **conv2_pos)

    def load_genome(self, state_dict):
        cppn_state = {k[len('cppn.'):]: v for k, v in state_dict.items() if k.startswith('cppn.')}
        if cppn_state:
            try:
                self.cppn.load_state_dict(cppn_state)
                self.cppn.quantize_parameters()
                self.regenerate_from_cppn()
                return
            except Exception:
                pass
        # Fallback: load baked conv weights whose shapes still match.
        _load_matching_state(self, {k: v for k, v in state_dict.items() if torch.is_tensor(v)})

    def _rotate_ring_8way(self, ring, rotation_matrix, inverse=False):
        bucket = (torch.round(rotation_matrix / (torch.pi / 4)) % 8).long()
        d_indices = torch.arange(8, device=ring.device).view(8, 1, 1)
        source_idx = (d_indices + bucket.unsqueeze(0)) % 8 if inverse else (d_indices - bucket.unsqueeze(0)) % 8
        return torch.gather(ring, 0, source_idx)

    @staticmethod
    def _activate(x):
        if CONV1_ACTIVATION == "linear":
            return x
        if CONV1_ACTIVATION == "gaussian":
            return torch.exp(-x * x)
        if CONV1_ACTIVATION == "relu":
            return torch.relu(x)
        raise ValueError(f"unknown CONV1_ACTIVATION {CONV1_ACTIVATION!r}")

    def forward(self, anode_mask, anode_value, cathode_mask, field, rotation_matrix):
        """Returns the new continuous field (HIDDEN_CHANNELS, H, W) in (-1, 1)."""
        input_channels = torch.cat([
            anode_mask.unsqueeze(0),
            anode_value.unsqueeze(0),
            cathode_mask.unsqueeze(0) * float(DEST_INPUT_GAIN),
            field,
        ], dim=0)
        x = oriented_conv.conv1_forward(
            input_channels, self.conv1.weight, self.conv1.bias, rotation_matrix, self._bucket_offsets,
        )
        x = self._activate(x)
        x = self.conv2(x.unsqueeze(0)).squeeze(0)
        return torch.tanh(field + x[:self.OUT_CHANNELS])


# Back-compat alias for loaders / older names
EnergyDistributionCNN = CargoCNN


class CNNGeneticAlgorithm:
    def __init__(self, pop_size, mut_rate, mut_mag, device):
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.mut_mag = mut_mag
        self.device = device
        self.fittest_index = 0
        self.run_id = str(uuid.uuid1())[:4]
        self.subjects = [CargoCNN(device) for _ in range(pop_size)]
        self.fitness_scores = [0.0] * pop_size

    def reset_fitness(self):
        self.fitness_scores = [0.0] * self.pop_size

    def compute_generation(self):
        self.calc_fittest()
        self.crossover(self.subjects[self.fittest_index])
        self.mutate()

    def calc_fittest(self):
        # Fitness may be negative (−RMSD); pick true max
        best_i = 0
        best_f = self.fitness_scores[0]
        for i, fitness in enumerate(self.fitness_scores):
            if fitness > best_f:
                best_f = fitness
                best_i = i
        self.fittest_index = best_i

    def crossover(self, parent):
        for i in range(self.pop_size):
            if i == self.fittest_index:
                continue
            for name in ('fc1', 'fc2', 'fc3'):
                getattr(self.subjects[i].cppn, name).weight.data = getattr(parent.cppn, name).weight.data.clone()
                getattr(self.subjects[i].cppn, name).bias.data = getattr(parent.cppn, name).bias.data.clone()
            self.subjects[i].regenerate_from_cppn()

    def mutate(self):
        levels = BasicCPPN._disc_levels(self.device) if CPPN_DISCRETE else None
        n_levels = None if levels is None else levels.numel()
        for i in range(self.pop_size):
            if i == self.fittest_index:
                continue
            for layer in [self.subjects[i].cppn.fc1, self.subjects[i].cppn.fc2, self.subjects[i].cppn.fc3]:
                for tensor in (layer.weight, layer.bias):
                    mutation_mask = torch.rand_like(tensor) < self.mut_rate
                    if not mutation_mask.any():
                        continue
                    if CPPN_DISCRETE:
                        # Flip each hit locus to a *different* alphabet symbol (no no-op resample).
                        cur_idx = (tensor.unsqueeze(-1) - levels).abs().argmin(dim=-1)
                        offset = torch.randint(1, n_levels, tensor.shape, device=self.device)
                        new_idx = (cur_idx + offset) % n_levels
                        tensor.data[mutation_mask] = levels[new_idx[mutation_mask]]
                    else:
                        mutations = (torch.rand_like(tensor) - 0.5) * 2 * self.mut_mag
                        tensor.data[mutation_mask] += mutations[mutation_mask]
            self.subjects[i].regenerate_from_cppn()

    def save_model(self, index, generation=None, train_decay=None, train_repro=None):
        param_tag = ''
        if train_decay is not None and train_repro is not None:
            param_tag = f'_d{train_decay}_r{train_repro}'
        if generation is not None:
            filename = f'data/cnn_{self.run_id}{param_tag}_gen{generation}_{self.fitness_scores[index]:.6f}.pt'
        else:
            filename = f'data/cnn_{self.run_id}{param_tag}_{self.fitness_scores[index]:.6f}.pt'
        os.makedirs('data', exist_ok=True)
        torch.save(self.subjects[index].state_dict(), filename)
        print(f"Saved model: {filename}")

    def load_model(self, filename):
        try:
            state_dict = torch.load(filename, map_location=self.device)
            self.subjects[0].load_genome(state_dict)
            print(f"Loaded model: {filename}")
        except Exception as e:
            print(f"Couldn't load {filename}: {e}")

    def load_latest_model(self):
        files = glob.glob('data/cnn_*_gen*_*.pt')
        if not files:
            print("No saved models found in data/ directory")
            return False
        files.sort(key=os.path.getmtime, reverse=True)
        self.load_model(files[0])
        return True


_worker_device = None


def _init_worker(device_str):
    global _worker_device
    from config import DEVICE_TYPE
    if device_str.startswith('cuda'):
        _worker_device = torch.device(device_str)
    elif device_str == DEVICE_TYPE:
        _worker_device = torch.device(device_str)
    else:
        _worker_device = torch.device('cpu')
    import sys
    sys.modules[__name__].device = _worker_device


def _release_device_memory(torch_device):
    gc.collect()
    if torch_device.type == 'mps':
        torch.mps.empty_cache()
    elif torch_device.type == 'cuda':
        torch.cuda.empty_cache()


def _fitness_pad_indices():
    """Orbit pad starts used for GA/ES fitness (east=0, west=2 by default)."""
    explicit = globals().get("CNN_FITNESS_PAD_INDICES", None)
    if explicit is not None:
        return tuple(int(p) for p in explicit)
    if CNN_FITNESS_ALL_PADS:
        return tuple(range(max(1, int(DEST_ORBIT_PERIOD))))
    return (0,)


def _pad_fitness(deps, mean_rmsd, deliver_tick=None, max_time=None):
    """Per-dest score.

    episode mode: delivered * (DELIVER_BASE + SPEED_BONUS * (1 − t/T)) − RMSD_EPS*meanRMSD
    legacy modes: DEPOSIT_COEF * deps − RMSD_EPS * meanRMSD
    """
    if str(CNN_FITNESS_PAD_AGG).lower() == "episode":
        delivered = 1.0 if int(deps) > 0 else 0.0
        T = float(max_time) if max_time else float(CNN_TRAINING_MAX_TIME)
        speed = 0.0
        if delivered > 0.0 and deliver_tick is not None and T > 0.0:
            speed = max(0.0, 1.0 - float(deliver_tick) / T)
        return (
            delivered * (float(CNN_FITNESS_DELIVER_BASE) + float(CNN_FITNESS_SPEED_BONUS) * speed)
            - float(CNN_FITNESS_RMSD_EPS) * float(mean_rmsd)
        )
    return (
        float(CNN_FITNESS_DEPOSIT_COEF) * float(deps)
        - float(CNN_FITNESS_RMSD_EPS) * float(mean_rmsd)
    )


def _aggregate_pad_scores(pad_scores, pad_deps=None):
    """Combine per-dest scores: episode (default), softmin, min, or mean."""
    if not pad_scores:
        return 0.0
    agg = str(CNN_FITNESS_PAD_AGG).lower()
    mean_s = sum(pad_scores) / len(pad_scores)
    min_s = min(pad_scores)
    if agg == "episode":
        # Both dests count: the weakest dest sets the floor; the mean keeps a gradient when one is 0.
        return min_s + float(CNN_FITNESS_EPISODE_MEAN_WEIGHT) * mean_s
    if agg == "mean":
        return mean_s
    if agg == "min":
        return min_s
    # softmin: α = clip(mean_deps / GATE, 0, 1)
    if pad_deps is None or not pad_deps:
        mean_deps = 0.0
    else:
        mean_deps = sum(pad_deps) / len(pad_deps)
    gate = max(1e-6, float(CNN_FITNESS_SOFTMIN_GATE))
    alpha = max(0.0, min(1.0, mean_deps / gate))
    return (1.0 - alpha) * mean_s + alpha * min_s


# Fixed corner pairs. Kept for reference only; scoring and training use random pairs.
ADDER_PAIRS = (
    (-1.0, -1.0),
    (-1.0, 1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (0.0, 0.0),
    (0.5, -0.5),
    (-0.25, 0.75),
    (0.8, 0.2),
)

# Training draws fresh random (a, b) pairs every step. Scoring uses a fixed random set
# (same seed every run) that is never trained on.
# Operating range for sampled anode drives (keeps targets inside tanh's linear zone).
DRIVE_RANGE = 0.6
TRAIN_BATCH_PAIRS = 8
# Sensitivity loss: each step rolls out TRAIN_SENS_BASES random base pairs, each with a
# and b nudged by SENS_DELTA, and asks the cathode to move by +delta/2 for a and
# -delta/2 for b. That gives the weights a signal even while the output is flat.
TRAIN_SENS_BASES = 3
SENS_DELTA = 0.3
TRAIN_SENS_WEIGHT = 2.0
# The first steps train on sensitivity alone. With a deaf cathode the MSE gradient is
# mostly "fix the constant offset" and swamps the tiny sensitivity gradient.
SENS_ONLY_STEPS = 20
# Persistent state pool (Neural CA style): keeps evolved lattice states across steps
# so the network learns infinite-horizon stability and live anode transitions.
STATE_POOL_SIZE = 32
POOL_ROLLOUT_TICKS = 24
POOL_MAX_AGE = 300
HELDOUT_PAIR_COUNT = 32
HELDOUT_PAIR_SEED = 20241202


def _heldout_pairs():
    """Fixed random (a, b) in [-DRIVE_RANGE, DRIVE_RANGE]² for scoring. Same pairs every run."""
    rng = random.Random(HELDOUT_PAIR_SEED)
    lo, hi = -float(DRIVE_RANGE), float(DRIVE_RANGE)
    return tuple(
        (rng.uniform(lo, hi), rng.uniform(lo, hi))
        for _ in range(int(HELDOUT_PAIR_COUNT))
    )


def _adder_target(a, b):
    """(a − b) / 2. The average (a + b) / 2 is a different number whenever b ≠ 0."""
    return 0.5 * (float(a) - float(b))


def _diffusion_baseline_score():
    """Score of a field that has relaxed to the average of the two drives, on the held-out pairs."""
    scores = []
    for a, b in _heldout_pairs():
        average = 0.5 * (float(a) + float(b))
        scores.append(1.0 - abs(average - _adder_target(a, b)))
    return sum(scores) / len(scores)


def _silent_baseline_score():
    """Score of a field that stays at 0, on the held-out random pairs."""
    pairs = _heldout_pairs()
    return sum(1.0 - abs(_adder_target(a, b)) for a, b in pairs) / len(pairs)


def _cathode_prediction(cnn, om, a, b, ticks):
    """Differentiable rollout. The returned cathode value still has a grad path."""
    om.set_drive(a, b)
    field = om.hidden_channels.new_zeros(om.hidden_channels.shape)
    rot = om.rotation_matrix
    for _ in range(int(ticks)):
        om._write_anode_values()
        field = cnn(om.anode_mask, om.anode_value, om.cathode_mask, field, rot)
    x, y = om.cathode_xy
    return field[0, y, x]


def _cathode_window(cnn, om, a, b, start_tick, end_tick, init_field=None, return_field=False):
    """Differentiable rollout returning cathode reads for ticks start_tick..end_tick (1-indexed)."""
    om.set_drive(a, b)
    if init_field is None:
        field = om.hidden_channels.new_zeros(om.hidden_channels.shape)
    else:
        field = init_field.detach().to(om.hidden_channels.device, om.hidden_channels.dtype)
    rot = om.rotation_matrix
    x, y = om.cathode_xy
    reads = []
    start_t = max(1, int(start_tick))
    end_t = max(start_t, int(end_tick))
    for t in range(1, end_t + 1):
        om._write_anode_values()
        field = cnn(om.anode_mask, om.anode_value, om.cathode_mask, field, rot)
        if t >= start_t:
            reads.append(field[0, y, x])
    stacked = torch.stack(reads)
    if return_field:
        return stacked, field.detach()
    return stacked


def _pid_cathode_loss(preds, target):
    """PID trajectory loss over the post-arrival cathode window.

    P: per-tick squared error, I: squared steady-state offset, D: tick-to-tick oscillation.
    """
    err = preds - target
    p_term = (err ** 2).mean()
    i_term = err.mean() ** 2
    if preds.numel() > 1:
        d_term = ((preds[1:] - preds[:-1]) ** 2).mean()
    else:
        d_term = preds.new_tensor(0.0)
    return float(PID_KP) * p_term + float(PID_KI) * i_term + float(PID_KD) * d_term


def _adder_window(world_size, gap=None):
    """Post-arrival supervision window (start_tick, end_tick) for a 3×3 kernel."""
    if gap is None:
        gap = max(3, int(world_size) // 6)
    gap = int(gap)
    return (gap + 2, gap + 32)


def _adder_ticks(world_size, gap=None):
    """Long enough for a 3×3 kernel to carry a signal from anode to cathode and settle."""
    return _adder_window(world_size, gap)[1]


def _run_adder_episode(cnn, world_size, a, b, ticks):
    """Fresh field, fixed ports, one (a, b) drive. Returns the cathode read."""
    sim = Simulation(enable_debug=False, world_size=world_size)
    om = sim.organism_manager
    if hasattr(cnn, "reset"):
        cnn.reset()
    om.cargo_cnn = cnn
    om.place_adder_ports()
    om.set_drive(a, b)
    om.begin_episode()
    pred = 0.0
    for _ in range(int(ticks)):
        om.step()
    pred = om.read_cathode()
    del sim
    return pred


def _evaluate_cnn_worker(args):
    """Score mean(1 − |cathode − (a−b)/2|) over ADDER_PAIRS. mean_deps is the mean |error|."""
    cnn_state_dict = args[0]
    world_size = args[1]
    max_time = args[2]
    collect_tick_data = args[4]
    layout_seeds = args[5] if len(args) > 5 else None

    global _worker_device
    # ES-HyperNEAT: pickled NEAT genome → substrate phenotype
    if isinstance(cnn_state_dict, dict) and cnn_state_dict.get("_es_hyperneat"):
        from es_hyperneat import CargoESPolicy
        cnn = CargoESPolicy(_worker_device)
        cnn.load_state_dict(cnn_state_dict)
    else:
        cnn = CargoCNN(_worker_device)
        conv_state = {
            k: v for k, v in cnn_state_dict.items()
            if k.startswith("conv1.") or k.startswith("conv2.")
        }
        if conv_state:
            _load_matching_state(cnn, conv_state)
        else:
            cnn.load_genome(cnn_state_dict)

    seeds = list(layout_seeds) if layout_seeds else [None]
    layout_scores = []
    layout_deps = []
    layout_rmsds = []
    tick_data = []
    for seed in seeds:
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        scores = []
        errors = []
        ticks = _adder_ticks(world_size)
        for a, b in ADDER_PAIRS:
            pred = _run_adder_episode(cnn, world_size, a, b, ticks)
            err = abs(pred - _adder_target(a, b))
            scores.append(1.0 - err)
            errors.append(err)
        layout_scores.append(sum(scores) / len(scores))
        layout_deps.append(sum(errors) / len(errors))
        layout_rmsds.append(sum(errors) / len(errors))

    fitness = sum(layout_scores) / len(layout_scores)
    mean_deps = sum(layout_deps) / len(layout_deps)
    mean_rmsd = sum(layout_rmsds) / len(layout_rmsds)
    del cnn
    _release_device_memory(_worker_device)
    return (fitness, tick_data, mean_deps, mean_rmsd)


class CNNEvaluator:
    def __init__(self, world_size, max_time, device):
        self.world_size = world_size
        self.max_time = max_time
        self.device = device
        self.grapher = None
        self.current_generation_max_fitness = 0.0
        self.pool = None

    def _ensure_pool(self):
        if self.pool is None:
            pool_kwargs = {
                'processes': TRAIN_WORKER_COUNT,
                'initializer': _init_worker,
                'initargs': (str(self.device),),
            }
            if TRAIN_WORKER_MAX_TASKS is not None:
                pool_kwargs['maxtasksperchild'] = TRAIN_WORKER_MAX_TASKS
            self.pool = multiprocessing.Pool(**pool_kwargs)

    def close_pool(self):
        if self.pool is not None:
            try:
                self.pool.close()
                self.pool.join(timeout=5)
            except Exception:
                pass
            try:
                self.pool.terminate()
            except Exception:
                pass
            self.pool = None

    def evaluate_population(self, subjects, pop_size):
        collect_tick_data = self.grapher is not None
        n_layouts = max(1, int(CNN_FITNESS_LAYOUTS))
        layout_seeds = [int(CNN_FITNESS_LAYOUT_SEED) + i for i in range(n_layouts)]
        if not getattr(self, "_printed_layout_seeds", False):
            print(f"Fixed layout seed(s) for all gens: {layout_seeds}")
            self._printed_layout_seeds = True

        args_list = []
        es_mode = False
        for i in range(pop_size):
            sd = subjects[i].state_dict()
            if isinstance(sd, dict) and sd.get("_es_hyperneat"):
                # Phenotype included — ES-HyperNEAT is CPU-bound; eval in-process.
                cpu_state = sd
                es_mode = True
            else:
                cpu_state = {
                    k: v.cpu().clone()
                    for k, v in sd.items()
                    if k.startswith("conv1.") or k.startswith("conv2.")
                }
            spec = _current_train_map()
            map_arg = None
            if spec is not None:
                map_arg = {
                    "id": spec["id"],
                    "mode": spec.get("mode"),
                    "pads": tuple(spec.get("pads") or ()),
                    "radius": None if spec.get("radius") is None else float(spec["radius"]),
                    "near": spec.get("near"),
                    "far": spec.get("far"),
                    "ticks": spec.get("ticks"),
                }
            args_list.append((
                cpu_state, self.world_size, self.max_time, i, collect_tick_data, layout_seeds, map_arg,
            ))
        if es_mode:
            # Serial: phenotype activate() is Python; pool spawn overhead dominates.
            global _worker_device
            _worker_device = self.device
            results = [_evaluate_cnn_worker(a) for a in args_list]
        else:
            self._ensure_pool()
            results = self.pool.map(_evaluate_cnn_worker, args_list)
        fitness_scores = [fitness for fitness, *_ in results]
        self.last_metrics = [(deps, mean_rmsd) for _, _, deps, mean_rmsd in results]
        if self.grapher is not None:
            for i, (_fitness, tick_data, *_rest) in enumerate(results):
                for t, rmsd, n_cargo, *_ in tick_data:
                    self.grapher.enqueue_tick(t, self.current_generation_max_fitness, [n_cargo], 0, 0, n_cargo)
                    self.grapher.enqueue_bot_tick(i, t, n_cargo, n_cargo, 0, n_cargo)
                try:
                    self.grapher.process_queued()
                except Exception:
                    pass
        del args_list, results
        _release_device_memory(self.device)
        return fitness_scores


class CNNEvolutionDriver:
    """Legacy ternary/continuous GA driver (TRAIN_ENGINE=ga)."""

    def __init__(self, world_size, epochs=100, max_time=100):
        self.world_size = world_size
        self.epochs = epochs
        self.max_time = max_time
        self.ga = CNNGeneticAlgorithm(CNN_POPULATION_SIZE, CNN_MUTATION_RATE, CNN_MUTATION_MAGNITUDE, device)
        self.evaluator = CNNEvaluator(world_size, max_time, device)
        self.grapher = None
        self.replay_simulation = None

    def create_replay_simulation(self, best_cnn):
        global current_best_cnn, replay_mode
        self.replay_simulation = Simulation()
        self.replay_simulation.organism_manager.cargo_cnn = best_cnn
        current_best_cnn = best_cnn
        replay_mode = True
        if 'current_simulation' in globals():
            try:
                current_simulation.replay_simulation = self.replay_simulation
            except Exception:
                pass

    def run_evolution(self, train_decay=None, train_repro=None):
        print(f"\nStarting CNN Evolution (GA) - {self.epochs} generations")
        print(f"Population size: {CNN_POPULATION_SIZE}")
        print(_eval_banner(self.world_size, self.max_time))
        print(f"Using {TRAIN_WORKER_COUNT} worker processes (maxtasksperchild={TRAIN_WORKER_MAX_TASKS})")
        try:
            for gen in range(self.epochs):
                print(f"\nGeneration {gen + 1}/{self.epochs}")
                print("Evaluating population...")
                if self.grapher is not None:
                    self.evaluator.grapher = self.grapher
                fitness_scores = self.evaluator.evaluate_population(self.ga.subjects, CNN_POPULATION_SIZE)
                self.ga.fitness_scores = fitness_scores
                metrics = getattr(self.evaluator, "last_metrics", [(0.0, float("nan"))] * len(fitness_scores))
                for i, fitness in enumerate(fitness_scores):
                    deps, mean_rmsd = metrics[i]
                    print(
                        f"CNN {i}: fitness = {fitness:.6f}  "
                        f"(deps={deps:.2f} meanRMSD={mean_rmsd:.6f})"
                    )
                self.ga.compute_generation()
                best_i = self.ga.fittest_index
                best_fitness = self.ga.fitness_scores[best_i]
                best_deps, best_rmsd = metrics[best_i]
                print(
                    f"Best fitness: {best_fitness:.6f}  "
                    f"(deps={best_deps:.2f} meanRMSD={best_rmsd:.6f})"
                )
                print(f"Best CNN conv1 weight shape: {self.ga.subjects[best_i].conv1.weight.data.shape}")
                print(f"Best CNN conv2 weight shape: {self.ga.subjects[best_i].conv2.weight.data.shape}")
                self.ga.save_model(self.ga.fittest_index, generation=gen + 1,
                                   train_decay=train_decay, train_repro=train_repro)
                if self.grapher is not None:
                    self.create_replay_simulation(self.ga.subjects[self.ga.fittest_index])
                    if not hasattr(self, 'best_history'):
                        self.best_history = []
                    self.best_history.append(best_fitness)
                    self.evaluator.grapher = self.grapher
                    self.evaluator.current_generation_max_fitness = best_fitness
                    self.grapher.enqueue_generation(gen + 1, self.best_history, fitness_scores)
                    self.grapher.process_queued()
                    self.grapher.reset_tick_metrics()
                self.ga.reset_fitness()
        finally:
            self.evaluator.close_pool()
        print("\nEvolution completed!")
        return self.ga.subjects[self.ga.fittest_index]


class ESHyperNEATEvolutionDriver:
    """NEAT HyperNEAT (CPPN→CNN) or optional PUREPLES ES substrate."""

    def __init__(self, world_size, epochs=100, max_time=100):
        from es_hyperneat import ESHyperNEATPopulation
        self.world_size = world_size
        self.epochs = epochs
        self.max_time = max_time
        self.pop = ESHyperNEATPopulation(
            device, pop_size=int(ES_POPULATION_SIZE), cargo_cnn_cls=CargoCNN
        )
        self.evaluator = CNNEvaluator(world_size, max_time, device)
        self.grapher = None
        self.replay_simulation = None
        self.best_history = []

    def create_replay_simulation(self, best_cnn):
        global current_best_cnn, replay_mode
        self.replay_simulation = Simulation()
        if hasattr(best_cnn, "reset"):
            best_cnn.reset()
        self.replay_simulation.organism_manager.cargo_cnn = best_cnn
        current_best_cnn = best_cnn
        replay_mode = True

    def run_evolution(self, train_decay=None, train_repro=None):
        from es_hyperneat import ES_VERSION, es_params
        mode = "ES-HyperNEAT (QuadTree)" if ES_EVOLVABLE_SUBSTRATE else "HyperNEAT (CPPN→CNN)"
        print(f"\nStarting {mode} - {self.epochs} generations")
        if ES_EVOLVABLE_SUBSTRATE:
            print(f"NEAT pop={ES_POPULATION_SIZE} substrate={ES_VERSION} params={es_params(ES_VERSION)}")
        else:
            print(f"NEAT pop={ES_POPULATION_SIZE} · CPPN heads → CargoCNN kernels (GPU)")
        print(_eval_banner(self.world_size, self.max_time))
        print(f"Using {TRAIN_WORKER_COUNT} worker processes (maxtasksperchild={TRAIN_WORKER_MAX_TASKS})")
        try:
            for gen in range(self.epochs):
                print(f"\nGeneration {gen + 1}/{self.epochs}")
                print("Evaluating population...")
                if self.grapher is not None:
                    self.evaluator.grapher = self.grapher
                n = len(self.pop.subjects)
                fitness_scores = self.evaluator.evaluate_population(self.pop.subjects, n)
                metrics = getattr(self.evaluator, "last_metrics", [(0.0, float("nan"))] * n)
                label = "ES" if ES_EVOLVABLE_SUBSTRATE else "CNN"
                for i, fitness in enumerate(fitness_scores):
                    deps, mean_rmsd = metrics[i]
                    print(
                        f"{label} {i}: fitness = {fitness:.6f}  "
                        f"(deps={deps:.2f} meanRMSD={mean_rmsd:.6f})"
                    )
                best_i = int(max(range(n), key=lambda i: fitness_scores[i]))
                best_fitness = float(fitness_scores[best_i])
                best_deps, best_rmsd = metrics[best_i]
                print(
                    f"Best fitness: {best_fitness:.6f}  "
                    f"(deps={best_deps:.2f} meanRMSD={best_rmsd:.6f})"
                )
                write_job_status({
                    "run": self.pop.run_id,
                    "status": "running",
                    "gen": gen + 1,
                    "total": self.epochs,
                    "best": best_fitness,
                    "deps": float(best_deps),
                    "rmsd": float(best_rmsd),
                    "pmin": float(min(fitness_scores)),
                    "pmax": float(max(fitness_scores)),
                    "hist_row": [
                        gen + 1, best_fitness, float(best_deps), float(best_rmsd),
                        float(min(fitness_scores)), float(max(fitness_scores)),
                    ],
                    "notes": f"job {self.pop.run_id}",
                })
                self.pop.fittest_index = best_i
                elite_genome = self.pop._genome_list[best_i]
                self.pop.best_genome = elite_genome
                self.pop.save_best(gen + 1, best_fitness)
                self.pop.tell_and_step(fitness_scores)
                if self.grapher is not None:
                    replay = self.pop.best_policy()
                    self.create_replay_simulation(replay)
                    self.best_history.append(best_fitness)
                    self.evaluator.current_generation_max_fitness = best_fitness
                    self.grapher.enqueue_generation(gen + 1, self.best_history, fitness_scores)
                    self.grapher.process_queued()
                    self.grapher.reset_tick_metrics()
        finally:
            try:
                self.evaluator.close_pool()
            finally:
                write_job_status({"status": "done"})
        print("\nEvolution completed!")
        return self.pop.best_policy()


class CargoManager:
    """Full live lattice: source center, dest orbits, respawn-on-deposit, 8-way hand-off."""

    def __init__(self, world_size, source_xy=None, dest_xy=None, orbit_radius=None):
        self.world_size = world_size

        def _scale_coord(v):
            if world_size == WORLD_SIZE:
                return v
            return int(round(v * (world_size - 1) / max(1, WORLD_SIZE - 1)))

        def _pad(xy, explicit):
            x, y = xy
            if not explicit and world_size != WORLD_SIZE:
                x, y = _scale_coord(x), _scale_coord(y)
            return (int(x) % world_size, int(y) % world_size)

        self.source_xy = _pad(source_xy if source_xy is not None else CARGO_SOURCE, source_xy is not None)
        if orbit_radius is not None:
            self.orbit_radius = float(orbit_radius)
        elif world_size != WORLD_SIZE:
            self.orbit_radius = float(max(2, _scale_coord(DEST_ORBIT_RADIUS)))
        else:
            self.orbit_radius = float(DEST_ORBIT_RADIUS)
        self.orbit_omega = (2.0 * math.pi) / max(1, DEST_ORBIT_PERIOD)
        self.orbit_angle = 0.0

        self.topology_matrix = torch.ones((world_size, world_size), dtype=torch.float32, device=device)
        self.cargo = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.hidden_channels = torch.zeros((HIDDEN_CHANNELS, world_size, world_size), dtype=torch.float32, device=device)
        self.rotation_matrix = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        # -1 = no receive (spawn / empty) → face 0; else ring dir cargo arrived from
        self.receive_dir = torch.full(
            (world_size, world_size), -1, dtype=torch.long, device=device
        )
        self.source_mask = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.dest_mask = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.source_mask[self.source_xy[1], self.source_xy[0]] = 1.0
        if dest_xy is not None:
            self._set_dest(*_pad(dest_xy, True))
        else:
            self.update_orbit_dest(advance=False)
        self.deposits = 0
        self.dest_counts = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.split_counts = False
        self.tick = 0
        self.spawn_if_empty = True
        self.dest_pinned = False
        self.reset_on_arrival = True
        self.cargo_per_frame = 0.0
        self._spawn_acc = 0.0
        self._cargo_cnn = CargoCNN(device)
        self.energy_distribution_cnn = self._cargo_cnn
        self.anode_mask = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.anode_value = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.cathode_mask = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.anode_xy = ((0, 0), (0, 0))
        self.cathode_xy = (0, 0)
        self.anode_drive = (0.5, 0.4) if (EXCITABLE_MEDIUM and EXCITABLE_MUX) else (0.5, -0.25)
        self.excitable = bool(_MEDIUM["excitable"])
        self.excitable_model = None   # trained input gains + readout, from a checkpoint
        self.excitable_mux = None     # trained gradient-steered multiplexer checkpoint
        self._exc_v = None            # recovery variable v (CPU) when h1 displays phi
        self._phi_cache = {}
        self._decode_cache = {}
        self._decode_last = (None, 0.0, 0.0)
        self.cathode_xy_pair = None
        self.place_adder_ports()

    @property
    def cargo_cnn(self):
        return self._cargo_cnn

    @cargo_cnn.setter
    def cargo_cnn(self, cnn):
        if isinstance(cnn, excitable_mux.ExcitableMux):
            self.excitable_mux = cnn
            self.excitable_model = None
            self._phi_cache = {}
            self._exc_v = None
            return
        if isinstance(cnn, excitable_train.ExcitableReadout):
            # An excitable checkpoint: the medium stays fixed; its learned input
            # gains and readout are what the viewer plays back.
            self.excitable_model = cnn
            self.excitable_mux = None
            self._decode_cache = {}
            self._decode_last = (None, 0.0, 0.0)
            return
        self.excitable_model = None
        self.excitable_mux = None
        self._cargo_cnn = cnn
        self.energy_distribution_cnn = cnn

    def place_adder_ports(self, gap=None):
        """Place ports: 1-to-2 mux layout when EXCITABLE_MUX is active, else A-C-B."""
        if self.excitable and EXCITABLE_MUX:
            lay = excitable_mux.mux_layout(self.world_size, gap=gap)
            self.adder_gap = int(lay["gap"])
            src_y, src_x = lay["source"]
            sel_y, sel_x = lay["select"]
            c1_y, c1_x = lay["c1"]
            c2_y, c2_x = lay["c2"]
            self.anode_xy = ((src_x, src_y), (sel_x, sel_y))
            self.cathode_xy = (c1_x, c1_y)
            self.cathode_xy_pair = ((c1_x, c1_y), (c2_x, c2_y))
            self.anode_mask.zero_()
            self.cathode_mask.zero_()
            for x, y in self.anode_xy:
                self.anode_mask[y, x] = 1.0
            for x, y in self.cathode_xy_pair:
                self.cathode_mask[y, x] = 1.0
            self._write_anode_values()
            return
        H = self.world_size
        cx, cy = int(self.source_xy[0]), int(self.source_xy[1])
        if gap is None:
            gap = max(3, H // 6)
        self.adder_gap = int(gap)

        def clamp(x, y):
            return max(0, min(H - 1, int(x))), max(0, min(H - 1, int(y)))

        cat = clamp(cx, cy)
        a1 = clamp(cx - gap, cy)
        a2 = clamp(cx + gap, cy)
        if a1 == cat:
            a1 = clamp(cx - 1, cy)
        if a2 == cat or a2 == a1:
            a2 = clamp(cx + 1, cy)
        self.anode_xy = (a1, a2)
        self.cathode_xy = cat
        self.cathode_xy_pair = None
        self.anode_mask.zero_()
        self.cathode_mask.zero_()
        for x, y in (a1, a2):
            self.anode_mask[y, x] = 1.0
        self.cathode_mask[cat[1], cat[0]] = 1.0
        self._write_anode_values()

    def set_drive(self, a, b):
        """Clamp the two anode signals. Each value is in [-1, 1]."""
        self.anode_drive = (float(a), float(b))
        self._write_anode_values()

    def _write_anode_values(self):
        self.anode_value.zero_()
        for (x, y), value in zip(self.anode_xy, self.anode_drive):
            self.anode_value[y, x] = float(value)

    def read_cathode(self):
        x, y = self.cathode_xy
        return float(self.hidden_channels[0, y, x].detach().item())

    def _set_dest(self, x, y):
        H = self.world_size
        nx, ny = int(x) % H, int(y) % H
        if (nx, ny) == self.source_xy:
            # Keep dest off the source pad
            nx = (nx + max(1, int(round(self.orbit_radius)))) % H
        self.dest_xy = (nx, ny)
        self.dest_mask.zero_()
        self.dest_mask[ny, nx] = 1.0

    def toggle_dest(self, x, y):
        """Add a dest on an empty cell, or remove one that is already a dest."""
        H = self.world_size
        nx, ny = int(x) % H, int(y) % H
        if (nx, ny) == tuple(self.source_xy):
            return False
        if float(self.dest_mask[ny, nx].item()) > 0.5:
            self.dest_mask[ny, nx] = 0.0
            left_y, left_x = torch.where(self.dest_mask > 0.5)
            if left_x.numel() > 0:
                self.dest_xy = (int(left_x[0].item()), int(left_y[0].item()))
        else:
            self.dest_mask[ny, nx] = 1.0
            self.dest_xy = (nx, ny)
        self.dest_pinned = True
        return True

    def update_orbit_dest(self, advance=False):
        """Place dest on the circle around source; optionally step the angle."""
        sx, sy = self.source_xy
        x = sx + self.orbit_radius * math.cos(self.orbit_angle)
        y = sy + self.orbit_radius * math.sin(self.orbit_angle)
        self._set_dest(int(round(x)), int(round(y)))
        if advance:
            self.orbit_angle += self.orbit_omega

    def auto_drop(self):
        """Clear cargo on any dest cell and count a deposit; optionally rotate dest 90°."""
        on_dest = (self.cargo > 0.5) & (self.dest_mask > 0.5)
        n = int(on_dest.sum().item())
        if n <= 0:
            return
        self.dest_counts += on_dest.to(dtype=self.dest_counts.dtype)
        self.cargo = torch.where(on_dest, torch.zeros_like(self.cargo), self.cargo)
        self.receive_dir = torch.where(on_dest, torch.full_like(self.receive_dir, -1), self.receive_dir)
        self.deposits += n
        # freeze_orbit or DEST_ADVANCE_ON_DEPOSIT=False → keep dest fixed; next episode is a new sim.
        if getattr(self, "freeze_orbit", False) or not DEST_ADVANCE_ON_DEPOSIT:
            return
        self.orbit_angle += self.orbit_omega
        self.update_orbit_dest(advance=False)

    def auto_pick(self):
        """Spawn cargo at source whenever the world has no cargo (initial + after deposit)."""
        if not getattr(self, "spawn_if_empty", True):
            return
        if self.cargo.sum() > 0.5:
            return
        sy, sx = self.source_xy[1], self.source_xy[0]
        self.cargo[sy, sx] = 1.0
        self.receive_dir[sy, sx] = -1  # spawned → face 0

    def spawn_continuous(self):
        """Spawn cargo_per_frame new cargo this tick. Fractions carry to later ticks."""
        rate = float(getattr(self, "cargo_per_frame", 0.0))
        if rate <= 0.0:
            self._spawn_acc = 0.0
            return
        self._spawn_acc = float(getattr(self, "_spawn_acc", 0.0)) + rate
        while self._spawn_acc >= 1.0:
            if not self.add_cargo():
                self._spawn_acc = min(self._spawn_acc, 0.999)
                return
            self._spawn_acc -= 1.0

    def add_cargo(self):
        """Place one more cargo on the empty cell nearest the source."""
        sy, sx = int(self.source_xy[1]), int(self.source_xy[0])
        empty = self.cargo <= 0.5
        if not bool(empty.any().item()):
            return False
        ys, xs = torch.where(empty)
        dist = (ys.float() - sy).abs() + (xs.float() - sx).abs()
        i = int(dist.argmin().item())
        y, x = int(ys[i].item()), int(xs[i].item())
        self.cargo[y, x] = 1.0
        self.receive_dir[y, x] = -1
        self.spawn_if_empty = True
        return True

    def remove_cargo(self):
        """Remove the cargo nearest the source. An empty world stays empty."""
        occupied = self.cargo > 0.5
        if not bool(occupied.any().item()):
            return False
        sy, sx = int(self.source_xy[1]), int(self.source_xy[0])
        ys, xs = torch.where(occupied)
        dist = (ys.float() - sy).abs() + (xs.float() - sx).abs()
        i = int(dist.argmin().item())
        y, x = int(ys[i].item()), int(xs[i].item())
        self.cargo[y, x] = 0.0
        self.receive_dir[y, x] = -1
        if float(self.cargo.sum().item()) <= 0.5:
            self.spawn_if_empty = False
        return True

    def cargo_rmsd(self):
        """Euclidean RMSD of cargo cells to the nearest dest (no wrap)."""
        ys, xs = torch.where(self.cargo > 0.5)
        if ys.numel() == 0:
            return 0.0
        dys, dxs = torch.where(self.dest_mask > 0.5)
        if dxs.numel() == 0:
            return 0.0
        ddx = xs.float().unsqueeze(1) - dxs.float().unsqueeze(0)
        ddy = ys.float().unsqueeze(1) - dys.float().unsqueeze(0)
        nearest = (ddx * ddx + ddy * ddy).min(dim=1).values
        return torch.sqrt(nearest.mean()).item()

    def _handoff_tables(self):
        """Cached coordinate grids for the cargo scatter. Rebuilt if the device changes."""
        dev = self.cargo.device
        H = self.world_size
        key = (H, str(dev))
        cached = getattr(self, "_handoff_cache", None)
        if cached is None or cached[0] != key:
            ring = torch.tensor(CargoCNN._RING_DYDX, dtype=torch.long, device=dev)
            ys = torch.arange(H, device=dev).view(H, 1).expand(H, H)
            xs = torch.arange(H, device=dev).view(1, H).expand(H, H)
            self._handoff_cache = (key, ring[:, 0].contiguous(), ring[:, 1].contiguous(), ys, xs)
        return self._handoff_cache[1:]

    def apply_handoff_dirs(self, dirs):
        """Move cargo one step along per-cell ring dirs. The whole scatter stays on device.

        No wrap: a step off the grid stays put. A step onto an occupied cell stays put.
        If several cargos choose the same empty cell, the lowest ring index wins and
        the others stay. Arrival receive_dir is the opposite ring index.
        """
        H = self.world_size
        dev = self.cargo.device
        dirs = dirs.to(device=dev, dtype=torch.long)
        occupied = self.cargo > 0.5
        ring_dy, ring_dx, ys, xs = self._handoff_tables()
        d_safe = dirs.clamp(0, 7)
        ny = ys + ring_dy[d_safe]
        nx = xs + ring_dx[d_safe]
        inb = occupied & (dirs >= 0) & (dirs < 8) & (ny >= 0) & (ny < H) & (nx >= 0) & (nx < H)
        ny_c = ny.clamp(0, H - 1)
        nx_c = nx.clamp(0, H - 1)
        # Occupancy is the pre-move grid, so two cargos cannot swap through each other.
        can = inb & ~occupied[ny_c, nx_c]

        # Lowest ring index wins a shared target; lin breaks an equal-index tie
        # the way the old row-major scan did (strict <, first writer keeps it).
        # Float keys stay exact for these grid sizes and amin-scatter on MPS.
        big = H * H
        sentinel = float(8 * big)
        lin = ys * H + xs
        key = torch.where(
            can,
            (dirs * big + lin).to(torch.float32),
            torch.full((H, H), sentinel, device=dev),
        )
        flat_t = (ny_c * H + nx_c).reshape(-1)
        claim = torch.full((H * H,), sentinel, device=dev)
        claim.scatter_reduce_(0, flat_t, key.reshape(-1), reduce="amin", include_self=True)
        wins = can & (key == claim.view(H, H)[ny_c, nx_c])

        new_cargo = torch.where(wins, torch.zeros_like(self.cargo), self.cargo).reshape(-1)
        cargo_w = torch.where(wins, torch.ones_like(self.cargo), torch.zeros_like(self.cargo))
        new_cargo.scatter_reduce_(0, flat_t, cargo_w.reshape(-1), reduce="amax", include_self=True)
        new_cargo = new_cargo.view(H, H)

        recv_w = torch.where(wins, ((dirs + 4) % 8 + 1).to(torch.float32), torch.zeros((H, H), device=dev))
        recv_grid = torch.zeros((H * H,), device=dev)
        recv_grid.scatter_reduce_(0, flat_t, recv_w.reshape(-1), reduce="amax", include_self=True)
        recv_grid = recv_grid.view(H, H)
        arrived = recv_grid > 0
        new_receive = torch.where(wins, torch.full_like(self.receive_dir, -1), self.receive_dir)
        new_receive = torch.where(arrived, (recv_grid - 1).to(torch.long), new_receive)

        self.cargo = new_cargo.clamp(0, 1)
        self.receive_dir = new_receive

    def apply_handoff(self, send_logits):
        """Legacy: move cargo along argmax send direction (8-ch logits)."""
        self.apply_handoff_dirs(send_logits.argmax(dim=0))

    def apply_gradient_handoff(self, h):
        """Cargo climbs the field: one step to the best of 8 neighbors, else stay.

        The neighbor argmax is one unfold on device. Ties keep the lowest ring index.
        """
        hp = torch.nn.functional.pad(h, (1, 1, 1, 1), value=float("-inf"))
        windows = hp.unfold(0, 3, 1).unfold(1, 3, 1)  # (H, W, 3, 3)
        nb = torch.stack([windows[:, :, ci, cj] for ci, cj in CargoCNN._RING_CIJ], dim=-1)
        best_val, best_k = nb.max(dim=-1)
        dirs = torch.where(best_val > h, best_k, torch.full_like(best_k, -1))
        self.apply_handoff_dirs(dirs)

    def update_cell_rotations(self):
        """
        Default face 0; any cell that received cargo faces anti-receive
        (continue along the path). No source/dest RF facing.
        """
        quarter = math.pi / 4.0
        received = self.receive_dir >= 0
        face = (self.receive_dir.clamp(min=0) + 4) % 8
        self.rotation_matrix = torch.where(
            received,
            face.to(dtype=self.rotation_matrix.dtype) * quarter,
            torch.zeros_like(self.rotation_matrix),
        )

    def begin_episode(self, pad_index=None):
        """Fresh cargo/hidden for a new episode; optionally snap dest to a pad."""
        self.spawn_if_empty = True
        self._spawn_acc = 0.0
        self.cargo.zero_()
        self.hidden_channels.zero_()
        self._exc_v = None
        self.receive_dir.fill_(-1)
        self.rotation_matrix.zero_()
        self.deposits = 0
        self.dest_counts.zero_()
        self.tick = 0
        if pad_index is not None:
            _set_orbit_pad(self, int(pad_index))
        self._write_anode_values()

    def snapshot_state(self):
        """Copy of the mutable episode state, for viewer step-back."""
        return {
            "cargo": self.cargo.clone(),
            "hidden": self.hidden_channels.clone(),
            "receive_dir": self.receive_dir.clone(),
            "rotation": self.rotation_matrix.clone(),
            "dest_mask": self.dest_mask.clone(),
            "deposits": int(self.deposits),
            "dest_counts": self.dest_counts.clone(),
            "tick": int(self.tick),
            "orbit_angle": float(self.orbit_angle),
            "dest_xy": tuple(self.dest_xy),
            "ep_deliveries": int(getattr(self, "ep_deliveries", 0)),
        }

    def restore_state(self, snap):
        self.cargo.copy_(snap["cargo"])
        self.hidden_channels.copy_(snap["hidden"])
        self.receive_dir.copy_(snap["receive_dir"])
        self.rotation_matrix.copy_(snap["rotation"])
        self.dest_mask.copy_(snap["dest_mask"])
        self.deposits = int(snap["deposits"])
        if "dest_counts" in snap:
            self.dest_counts.copy_(snap["dest_counts"])
        self.tick = int(snap["tick"])
        self.orbit_angle = float(snap["orbit_angle"])
        self.dest_xy = tuple(snap["dest_xy"])
        self.ep_deliveries = int(snap["ep_deliveries"])

    def step(self):
        """One field tick. Anode values are rewritten, then the field updates. No cargo move."""
        self._write_anode_values()
        with torch.no_grad():
            if self.excitable:
                field = self._excitable_step()
            else:
                field = self.cargo_cnn(
                    self.anode_mask, self.anode_value, self.cathode_mask,
                    self.hidden_channels, self.rotation_matrix,
                )
        self.hidden_channels = field.detach()
        self.tick += 1
        return 0.0

    def set_excitable(self, on):
        """Switch the field update between the learned CNN and the excitable medium.

        The field is reset to rest (0) so neither update starts from the other's state.
        """
        self.excitable = bool(on)
        self.hidden_channels = torch.zeros_like(self.hidden_channels)
        self._exc_v = None
        self._phi_cache = {}
        return self.excitable

    def _excitable_inputs(self):
        """Per-anode (offset, gain, patch radius, active) for the excitable medium.

        With a trained checkpoint these are the learned values, so the viewer injects
        current exactly as training did. Without one: offset 0 and the config gain.
        """
        model = self.excitable_model
        if model is None:
            gain = float(EXCITABLE_INPUT_GAIN)
            return [0.0, 0.0], [gain, gain], int(EXCITABLE_STIM_RADIUS), (True, True)
        active = (model.mode in ("both", "a"), model.mode in ("both", "b"))
        return (
            model.offset.detach().cpu().tolist(),
            model.gain.detach().cpu().tolist(),
            int(model.layout["radius"]),
            active,
        )

    def _excitable_stimulus(self):
        """Input current on the medium: each anode's drive spread over a patch (CPU tensor)."""
        offset, gain, radius, active = self._excitable_inputs()
        stim = torch.zeros((self.world_size, self.world_size), dtype=torch.float32)
        for i, ((x, y), drive) in enumerate(zip(self.anode_xy, self.anode_drive)):
            if not active[i]:
                continue
            stim[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] += (
                offset[i] + gain[i] * float(drive)
            )
        return stim

    def decoded_max(self, a, b):
        """The trained readout's estimate of max(a, b) for the held drives.

        Re-runs the trial the readout was trained on (a fresh medium, drive held), which
        costs a few tens of ms. Results are cached per drive pair, and while a slider is
        moving fast the last value is reused so dragging never stalls the viewer.
        """
        model = self.excitable_model
        if model is None:
            return self.read_cathode()
        key = (round(float(a), 2), round(float(b), 2))
        cached = self._decode_cache.get(key)
        if cached is not None:
            return cached
        last_key, last_value, last_t = self._decode_last
        now = time.time()
        if last_key is not None and now - last_t < 0.2:
            return last_value
        value, _ = excitable_train.decode_max(model, a, b)
        if len(self._decode_cache) > 512:
            self._decode_cache.clear()
        self._decode_cache[key] = value
        self._decode_last = (key, value, time.time())
        return value

    def _mux_phi(self, select_s):
        """Potential field phi(H, W) for select S (cached per 0.01 step)."""
        key = round(float(select_s), 2)
        cached = self._phi_cache.get(key)
        if cached is not None:
            return cached
        model = self.excitable_mux
        if model is not None:
            with torch.no_grad():
                phi = model.compute_phi(float(select_s))[0].detach().cpu()
        else:
            lay = excitable_mux.mux_layout(self.world_size, gap=getattr(self, "adder_gap", None))
            phi = excitable_mux.preview_phi(lay, float(select_s))
        if len(self._phi_cache) > 256:
            self._phi_cache.clear()
        self._phi_cache[key] = phi
        return phi

    def read_mux_source(self):
        """Returns normalized source A activator signal in [0, 1] (same scale as cathodes)."""
        ax, ay = self.anode_xy[0]
        u0, _ = excitable.rest_state()
        h0 = self.hidden_channels[0]
        u_src = float(h0[ay, ax].detach().item()) * excitable.DISPLAY_U_SCALE + u0
        return max(0.0, min(1.0, (u_src - u0) / 2.5))

    def read_mux_cathodes(self):
        """Returns normalized (c1, c2) activator signals in [0, 1] at the two cathodes."""
        pair = self.cathode_xy_pair
        if not pair:
            v = float(self.hidden_channels[0, self.cathode_xy[1], self.cathode_xy[0]].detach().item())
            return max(0.0, min(1.0, v)), 0.0
        (c1x, c1y), (c2x, c2y) = pair
        u0, _ = excitable.rest_state()
        h0 = self.hidden_channels[0]
        u1 = float(h0[c1y, c1x].detach().item()) * excitable.DISPLAY_U_SCALE + u0
        u2 = float(h0[c2y, c2x].detach().item()) * excitable.DISPLAY_U_SCALE + u0
        # Map rest (-1.2) -> 0, pulse peak (+1.5) -> 1
        s1 = max(0.0, min(1.0, (u1 - u0) / 2.5))
        s2 = max(0.0, min(1.0, (u2 - u0) / 2.5))
        return s1, s2

    def _excitable_step(self):
        """Advance the fixed FitzHugh-Nagumo medium. State lives in hidden_channels (rest = 0).

        In EXCITABLE_MUX mode, packets descend -grad(phi) through a smooth |grad phi| gate;
        h0 shows the excitable activator u and h1 shows the routing potential phi.
        """
        hidden = self.hidden_channels.detach().to("cpu", torch.float32)
        if EXCITABLE_MUX:
            u0, v0 = excitable.rest_state()
            u = hidden[0] * excitable.DISPLAY_U_SCALE + u0
            if self._exc_v is None or tuple(self._exc_v.shape) != tuple(u.shape):
                self._exc_v = torch.full_like(u, v0)
            v = self._exc_v
            drive_a, drive_s = float(self.anode_drive[0]), float(self.anode_drive[1])
            phi = self._mux_phi(drive_s)
            model = self.excitable_mux
            if model is not None:
                alpha = float(model.alpha.detach().item())
                gate_thresh = float(model.gate_thresh.detach().item())
                gate_temp = float(model.gate_temp.detach().item())
                gain_a = float(model.input_gain)
                radius = int(model.layout["radius"])
            else:
                alpha, gate_thresh, gate_temp = 0.80, 0.12, 0.06
                gain_a = excitable_mux.DEFAULT_INPUT_GAIN
                radius = 2
            ax, ay = self.anode_xy[0]
            amp = max(0.0, drive_a) * gain_a
            if amp > 0.0:
                gy, gx = excitable.grad_phi(phi)
                gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
                source_gate = torch.sigmoid((gmag - gate_thresh) / gate_temp)
                stim = excitable.point_stimulus(self.world_size, amp, (ay, ax), radius=radius) * source_gate
            else:
                stim = None
            for _ in range(max(1, int(EXCITABLE_TICKS_PER_STEP))):
                u, v = excitable.step_guided(
                    u, v, phi, stim, alpha=alpha, gate_thresh=gate_thresh, gate_temp=gate_temp,
                )
            self._exc_v = v
            h0 = (u - u0) / excitable.DISPLAY_U_SCALE
            h1 = torch.tanh(phi / 2.0)
            return torch.stack([h0, h1], dim=0).to(self.hidden_channels.device)
        u, v = excitable.decode(hidden)
        stimulus = self._excitable_stimulus()
        for _ in range(max(1, int(EXCITABLE_TICKS_PER_STEP))):
            u, v = excitable.step(u, v, stimulus)
        return excitable.encode(u, v).to(self.hidden_channels.device)

    def _hidden_beacon_aux(self, hidden_logits):
        """Train-only BCE: turn hidden ON at dest + Moore neighbors."""
        if float(RL_AUX_HIDDEN_BEACON_COEF) <= 0.0 or hidden_logits.numel() == 0:
            return None
        H = self.world_size
        dy, dx = int(self.dest_xy[1]), int(self.dest_xy[0])
        beacon_logits = []
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                beacon_logits.append(hidden_logits[0, (dy + oy) % H, (dx + ox) % H])
        return float(RL_AUX_HIDDEN_BEACON_COEF) * torch.nn.functional.binary_cross_entropy_with_logits(
            torch.stack(beacon_logits),
            torch.ones(len(beacon_logits), device=device),
        )

    def _sense_hidden(self, steps: int, with_beacon_aux: bool = False):
        """Hidden-only CNN updates (no cargo move) so a local dest beacon can form."""
        aux = None
        for _ in range(max(0, int(steps))):
            self.update_cell_rotations()
            _send, hidden_logits = self.cargo_cnn(
                self.cargo, self.source_mask, self.dest_mask, self.hidden_channels, self.rotation_matrix,
            )
            if with_beacon_aux:
                b = self._hidden_beacon_aux(hidden_logits)
                if b is not None:
                    aux = b if aux is None else (aux + b)
            self.hidden_channels = (hidden_logits > 0).float().detach()
        return aux

    def step_rl(self, sample=True):
        raise RuntimeError("RL path needs send heads; disabled in continuous-field mode (use --train).")

        """
        One RL tick: sample (or argmax) send actions for cargo cells.
        Returns (reward, log_prob_or_None, entropy_or_None, rmsd, deposited, aux_ce_or_None).
        Reward = DIST_SCALE * (rmsd_pre_move - rmsd_post_move) + DEPOSIT_REWARD * deposited.
        Deposit bonus is credited on the action that steps onto dest (not the respawn tick).
        aux_ce: optional CE toward dest step (train-only; not a GPS input).
        """
        self.auto_pick()
        rmsd_pre = self.cargo_rmsd()

        # Let hidden propagate from cells that see dest before the handoff decision.
        # Beacon aux is applied on sense forwards so gradients shape the relay.
        aux_ce = self._sense_hidden(
            getattr(self, '_sense_steps', 0),
            with_beacon_aux=bool(sample),
        )

        self.update_cell_rotations()
        send_logits, hidden_logits = self.cargo_cnn(
            self.cargo, self.source_mask, self.dest_mask, self.hidden_channels, self.rotation_matrix,
        )

        occupied = self.cargo > 0.5
        log_prob = None
        entropy = None
        if sample:
            b = self._hidden_beacon_aux(hidden_logits)
            if b is not None:
                aux_ce = b if aux_ce is None else (aux_ce + b)

        # Hidden stays non-differentiable binary state for the next tick's input
        self.hidden_channels = (hidden_logits > 0).float().detach()

        if occupied.any():
            ys, xs = torch.where(occupied)
            logits_n = send_logits[:, ys, xs].transpose(0, 1)  # (N, 8)
            # Temperature keeps sampling on-policy but sharp enough to finish deliveries.
            # T=1 (uniform-ish early on) almost never deposits within an episode; viewer
            # argmax deposits in ~7–9 ticks on the same checkpoint.
            temp = max(1e-3, float(getattr(self, '_rl_temperature', RL_TEMPERATURE)))
            dist = torch.distributions.Categorical(logits=logits_n / temp)
            if sample:
                actions = dist.sample()
            else:
                actions = logits_n.argmax(dim=-1)
            log_prob = dist.log_prob(actions).sum()
            entropy = dist.entropy().mean()
            if sample and float(RL_AUX_DEST_DIR_COEF) > 0.0:
                tgt = []
                rows = []
                for i in range(ys.numel()):
                    t = _local_dest_dir(int(ys[i]), int(xs[i]), self.dest_xy)
                    if t is not None:
                        tgt.append(t)
                        rows.append(logits_n[i])
                if tgt:
                    dir_ce = float(RL_AUX_DEST_DIR_COEF) * torch.nn.functional.cross_entropy(
                        torch.stack(rows, dim=0),
                        torch.tensor(tgt, dtype=torch.long, device=device),
                    )
                    aux_ce = dir_ce if aux_ce is None else (aux_ce + dir_ce)
            dirs = send_logits.argmax(dim=0).clone()
            dirs[ys, xs] = actions
            self.apply_handoff_dirs(dirs)
        else:
            # Still need a no-op path; no cargo to move
            pass

        # Shaping from pre-move → post-move (cargo still on dest if we just landed)
        rmsd_post = self.cargo_rmsd()
        deposits_before = self.deposits
        self.auto_drop()
        deposited = self.deposits - deposits_before
        if deposited:
            self.auto_pick()
        delta = rmsd_pre - rmsd_post
        reward = (
            RL_DIST_REWARD_SCALE * delta
            + RL_DEPOSIT_REWARD * float(deposited)
            + self._hidden_near_dest_bonus()
        )
        self.tick += 1
        return reward, log_prob, entropy, rmsd_post, deposited, aux_ce

    def _hidden_near_dest_bonus(self):
        """Small reward if hidden is active on dest or a Moore neighbor (local broadcast)."""
        scale = float(RL_HIDDEN_NEAR_DEST_REWARD)
        if scale <= 0.0 or self.hidden_channels.numel() == 0:
            return 0.0
        H = self.world_size
        dy, dx = int(self.dest_xy[1]), int(self.dest_xy[0])
        on = False
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                y = (dy + oy) % H
                x = (dx + ox) % H
                if float(self.hidden_channels[0, y, x].item()) > 0.5:
                    on = True
                    break
            if on:
                break
        return scale if on else 0.0


OrganismManager = CargoManager


def _sense_steps_for_radius(orbit_radius: float) -> int:
    """Hidden-only ticks before each move; grows as dest leaves the 3×3 RF."""
    scale = float(RL_SENSE_STEPS_PER_RADIUS)
    steps = int(max(0, int(round(float(orbit_radius) * scale)) - 1))
    # cheb distance ≈ round(r); once dest is outside Moore RF, need a beacon.
    if int(round(float(orbit_radius))) >= 2:
        steps = max(steps, int(RL_SENSE_STEPS_MIN_OUT_OF_RF))
    return steps


class Simulation:
    def __init__(self, enable_debug: bool = True, world_size=None, **_ignored):
        self.world_size = WORLD_SIZE if world_size is None else world_size
        self.organism_manager = CargoManager(self.world_size)
        self.logger = Logger()
        self.tick = 0
        self.enable_debug = enable_debug
        # Stub environment-like attrs for renderer compatibility
        self.environment = type('Env', (), {
            'terrain': torch.zeros((self.world_size, self.world_size), device=device),
            'hazard_mask': None,
            'environment_type': 0,
        })()

    def update_simulation(self):
        self.organism_manager.step()
        self.logger.update_fps()
        data = self.frame()
        if self.enable_debug and self.tick % DEBUG_PRINT_INTERVAL == 0:
            self.logger.log_tick(
                self.tick, 0, self.logger.get_debug_info(), None, None,
                float(data['cathode']), float(data['target']), float(data['rmsd']),
            )
        self.tick += 1
        return data

    def frame(self, rmsd=None):
        """Display dict for the current state, without stepping."""
        drive = self.organism_manager.anode_drive
        if self.organism_manager.excitable and EXCITABLE_MUX:
            # 1-to-2 packet multiplexer: target is the live source pulse waveform
            # routed to +0.5 (C1, S>=0) or -0.5 (C2, S<0), and 0 when A is off.
            a_val, s_val = float(drive[0]), float(drive[1])
            src_sig = self.organism_manager.read_mux_source()
            if a_val > 0.05:
                target = 0.5 * src_sig if s_val >= 0.0 else -0.5 * src_sig
            else:
                target = 0.0
            c1_sig, c2_sig = self.organism_manager.read_mux_cathodes()
            cathode = 0.5 * (c1_sig - c2_sig)
        elif self.organism_manager.excitable:
            # Legacy excitable max(a, b) mode.
            target = max(float(drive[0]), float(drive[1]))
            cathode = self.organism_manager.decoded_max(drive[0], drive[1])
        else:
            target = _adder_target(drive[0], drive[1])
            cathode = self.organism_manager.read_cathode()
        err = abs(cathode - target)
        return {
            'terrain': self.environment.terrain,
            'hazard': None,
            'topology': self.organism_manager.topology_matrix,
            'cargo': self.organism_manager.cargo,
            'energy': self.organism_manager.cargo,
            'new_cell_candidates': torch.zeros_like(self.organism_manager.topology_matrix, dtype=torch.bool),
            'hidden_channels': self.organism_manager.hidden_channels,
            'pending_birth_energy': torch.zeros_like(self.organism_manager.topology_matrix),
            'destroyed_energy': 0.0,
            'rmsd': err,
            'neg_rmsd': -err,
            'deposits': int(self.organism_manager.deposits),
            'deposit_label': None,
            'cathode': cathode,
            'target': target,
            'anode_a': float(drive[0]),
            'anode_b': float(drive[1]),
            'tick': int(self.organism_manager.tick),
            'fitness': 1.0 - err,
            'source_mask': self.organism_manager.anode_mask,
            'dest_mask': self.organism_manager.cathode_mask,
            'anode_value': self.organism_manager.anode_value,
            # Flux is derived from learned weights, so it is off for the fixed medium.
            'cnn': None if self.organism_manager.excitable else self.organism_manager.cargo_cnn,
        }

    def reset_for_replay(self):
        self.organism_manager = CargoManager(self.world_size)
        self.tick = 0


class Renderer:
    def __init__(self, world_size):
        self.world_size = world_size
        self.render_size = int(world_size * PIXEL_SCALE_FACTOR)
        self.filters_enabled = True
        self.texture_id = None
        self.opengl_initialized = False
        self.left_margin = 520
        self.top_margin = 50
        self.bottom_margin = 50
        self.right_margin = 50
        self.debug_text_enabled = True
        self.hidden_view_enabled = True
        self.h1_view_enabled = False
        self.disturbance_view_enabled = True
        self.gradient_view_enabled = True
        self.flux_view_enabled = True
        self.last_image = None
        self.model_label = "random CNN"
        self.gene_label = "—"
        self._gen_sel = 0
        self._gen_scroll = 0
        self._gen_follow_sel = True
        self._gen_jump_end = True
        self._gen_hits = []
        self._playing_path = None
        self._gene_cache = {}
        self.on_play = None
        self.paused = False
        self.speed = 1.0
        self._step = 0
        self._scrub_to = None
        self._scrubbing = False
        self._scrub_rect = None
        self._anode_sliders = []
        self._dragging_anode = None
        self._anode_drive = (0.5, -0.25)
        self._drive_request = None
        self._frames = []
        self.trace = []
        self.trace_pos = 0
        self._transport_hits = []
        self._cargo_delta = 0
        self._dest_cell = None
        self._restart = False
        self.cargo_per_frame = 0.0
        self._rate_edit = None
        self.library_open = False
        self.watching = False
        self._watch_loaded = None
        self._watch_label = ""
        self._watch_poll_t = 0.0
        self._lib_scroll = 0
        self._lib_hits = []
        self._lib_edit_id = None
        self._lib_edit = None
        self._library_cache = None
        self._save_request = False
        self._train_request = False
        self._new_job_request = False
        self._stop_request = False
        self._train_proc = None
        self._train_jobs = []
        self._live_jobs_t = 0.0
        self._live_jobs_cache = []
        self._job_status = None
        self._map_menu = False
        self._map_menu_path = None
        self._map_choice = None
        self._view_job = None
        self._view_run = None
        self.view_map = None
        self.viewer_map = "near"
        self._viewer_map_req = None
        self.reset_on_arrival = True
        self._load_library_id = None
        self._save_hit = None
        self._train_hit = None
        self.session = None
        self.rmsd_history = []
        self.align_history = []
        self.snr_history = []

    def toggle_hidden_view(self):
        self.hidden_view_enabled = not self.hidden_view_enabled
        self._hud_t = 0.0
        print(f"Field h0: {'ON' if self.hidden_view_enabled else 'OFF'}")

    def toggle_h1_view(self):
        self.h1_view_enabled = not self.h1_view_enabled
        self._hud_t = 0.0
        print(f"Field h1: {'ON' if self.h1_view_enabled else 'OFF'}")

    def toggle_disturbance_view(self):
        self.disturbance_view_enabled = not self.disturbance_view_enabled
        self._hud_t = 0.0
        print(f"Activity |Δh|: {'ON' if self.disturbance_view_enabled else 'OFF'}")

    def toggle_gradient_view(self):
        self.gradient_view_enabled = not self.gradient_view_enabled
        self._hud_t = 0.0
        print(f"Gradient highlight: {'ON' if self.gradient_view_enabled else 'OFF'}")

    def toggle_flux_view(self):
        self.flux_view_enabled = not self.flux_view_enabled
        self._hud_t = 0.0
        print(f"Signal flux: {'ON' if self.flux_view_enabled else 'OFF'}")

    def _compute_flux(self, hidden_channels, cnn):
        """Signed transport flux (Jx, Jy) induced by the learned 3×3 field kernel."""
        if hidden_channels is None or cnn is None or HIDDEN_CHANNELS < 1:
            return None
        conv1 = getattr(cnn, "conv1", None)
        conv2 = getattr(cnn, "conv2", None)
        if conv1 is None or conv2 is None:
            return None
        w1 = conv1.weight
        w2 = conv2.weight
        if w1.ndim != 4 or w1.shape[1] <= 3 or w1.shape[2] != 3 or w1.shape[3] != 3:
            return None
        with torch.no_grad():
            n_ch = min(int(hidden_channels.shape[0]), int(w1.shape[1]) - 3)
            h0 = hidden_channels[0].detach()
            dx = torch.tensor([[-1.0, 0.0, 1.0]], device=h0.device, dtype=h0.dtype)
            dy = torch.tensor([[-1.0], [0.0], [1.0]], device=h0.device, dtype=h0.dtype)
            jx = torch.zeros_like(h0)
            jy = torch.zeros_like(h0)
            for c in range(n_ch):
                hc = hidden_channels[c].detach()
                K = (w2[0, :, 0, 0].view(-1, 1, 1) * w1[:, 3 + c, :, :]).sum(dim=0).to(hc.device, hc.dtype)
                kx = (-dx * K).unsqueeze(0).unsqueeze(0)
                ky = (-dy * K).unsqueeze(0).unsqueeze(0)
                h4 = hc.unsqueeze(0).unsqueeze(0)
                jx = jx + torch.nn.functional.conv2d(h4, kx, padding=1)[0, 0]
                jy = jy + torch.nn.functional.conv2d(h4, ky, padding=1)[0, 0]
            return jx, jy

    def _active_field_channels(self, n_ch):
        """Field channel indices currently selected by Q (h0) and W (h1)."""
        ch = []
        if self.hidden_view_enabled and n_ch >= 1:
            ch.append(0)
        if self.h1_view_enabled and n_ch >= 2:
            ch.append(1)
        if not ch and n_ch >= 1:
            ch.append(0)
        return ch

    def _note_disturbance(self, snap):
        """Fold this frame into the per-channel live trail. Decay matches a 14-frame lookback."""
        h = snap["hidden"].detach()
        tick = int(snap["tick"])
        dest = snap.get("dest_xy")
        prev = getattr(self, "_dist_state", None)
        if prev is None or tick < prev[0] or dest != prev[1] or prev[2].shape != h.shape:
            self._dist_trail = None
        else:
            delta = (h - prev[2]).abs()
            trail = getattr(self, "_dist_trail", None)
            self._dist_trail = delta if trail is None else trail * 0.70 + delta
        self._dist_state = (tick, dest, h)

    def _disturbance_map(self):
        """Decaying trail of |Δh| up to the playhead for the active field channel(s)."""
        frames = self._frames
        i = int(self.trace_pos)
        if i <= 0 or i >= len(frames):
            return None
        if i == len(frames) - 1 and getattr(self, "_dist_trail", None) is not None:
            trail_all = self._dist_trail
            if trail_all.ndim == 3:
                chs = self._active_field_channels(int(trail_all.shape[0]))
                return trail_all[chs].amax(dim=0)
            return trail_all
        h0 = frames[i]["hidden"]
        chs = self._active_field_channels(int(h0.shape[0]))
        trail = torch.zeros(h0.shape[-2:], device=h0.device, dtype=h0.dtype)
        weight = 1.0
        decay = 0.70
        window = 14
        for k in range(i, max(0, i - window), -1):
            newer = frames[k]
            older = frames[k - 1]
            if int(newer["tick"]) < int(older["tick"]):
                break
            if newer.get("dest_xy") != older.get("dest_xy"):
                break
            diff = (newer["hidden"][chs] - older["hidden"][chs]).abs().amax(dim=0)
            trail = trail + weight * diff
            weight *= decay
        return trail

    def toggle_debug_text(self):
        self.debug_text_enabled = not self.debug_text_enabled

    def render_text(self, x, y, text):
        try:
            glRasterPos2f(x, y)
            for char in text:
                glut.glutBitmapCharacter(glut.GLUT_BITMAP_8_BY_13, ord(char))
        except Exception as e:
            print(f"Text rendering error: {e}")

    @staticmethod
    def _draw_rect(x, y, w, h, color):
        glColor4f(*color)
        glBegin(GL_QUADS)
        glVertex2f(x, y)
        glVertex2f(x + w, y)
        glVertex2f(x + w, y + h)
        glVertex2f(x, y + h)
        glEnd()

    @staticmethod
    def _draw_border(x, y, w, h, color):
        glColor4f(*color)
        glLineWidth(1.0)
        glBegin(GL_LINE_LOOP)
        glVertex2f(x + 0.5, y + 0.5)
        glVertex2f(x + w - 0.5, y + 0.5)
        glVertex2f(x + w - 0.5, y + h - 0.5)
        glVertex2f(x + 0.5, y + h - 0.5)
        glEnd()

    def _text(self, x, y, text, color, max_chars=32, font=None):
        glColor4f(*color)
        s = text if len(text) <= max_chars else (text[: max_chars - 1] + "~")
        try:
            glRasterPos2f(x, y)
            f = glut.GLUT_BITMAP_8_BY_13 if font is None else font
            for char in s:
                glut.glutBitmapCharacter(f, ord(char))
        except Exception as e:
            print(f"Text rendering error: {e}")

    def _field_signal_metrics(self, h, dest_mask):
        """Structure vs noise in the hidden field.

        SNR: variance of a 3x3 low-pass over variance of the residual (dB).
        Align: correlation of h with negative distance to the nearest dest.
        AC: mean lag-1 autocorrelation (smooth structure vs speckle).

        One host read for the whole set. The panel and the trace ask twice per tick.
        """
        key = h.data_ptr()
        if getattr(self, "_metric_key", None) == key:
            return self._metric_val

        def _corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            return (a * b).sum() / (a.norm() * b.norm() + 1e-8)

        low = torch.nn.functional.avg_pool2d(h[None, None], 3, stride=1, padding=1)[0, 0]
        resid = h - low
        sig = low.var(unbiased=False)
        noi = resid.var(unbiased=False)
        ac = 0.5 * (_corr(h[:, :-1], h[:, 1:]) + _corr(h[:-1, :], h[1:, :]))
        align = h.new_zeros(())
        if dest_mask is not None and dest_mask.shape == h.shape:
            height, width = int(h.shape[0]), int(h.shape[1])
            yy = torch.arange(height, device=h.device, dtype=h.dtype)
            xx = torch.arange(width, device=h.device, dtype=h.dtype)
            gy = yy.view(height, 1).expand(height, width).reshape(-1)
            gx = xx.view(1, width).expand(height, width).reshape(-1)
            dist2 = (gy.view(-1, 1) - gy.view(1, -1)) ** 2 + (gx.view(-1, 1) - gx.view(1, -1)) ** 2
            present = (dest_mask > 0.5).to(dtype=h.dtype).reshape(-1)
            dist2 = dist2 + (1.0 - present).view(1, -1) * 1e6
            stim = -torch.sqrt(dist2.min(dim=1).values.clamp(min=0).view(height, width))
            align = torch.where(present.sum() > 0, _corr(h, stim), align)
        sig_v, noi_v, ac_v, align_v = (
            torch.stack([sig, noi, ac, align]).detach().float().cpu().tolist()
        )
        snr = 10.0 * math.log10((sig_v + 1e-8) / (noi_v + 1e-8))
        frac = sig_v / (sig_v + noi_v + 1e-8)
        self._metric_key = key
        self._metric_val = (snr, align_v, frac, ac_v)
        return self._metric_val

    def _sparkline(self, x, y, w, h, values, ymin, ymax, color, fill_bg=True, cursor=None):
        if fill_bg:
            self._draw_rect(x, y, w, h, (0.045, 0.06, 0.09, 1.0))
        n_pts = len(values)
        if n_pts >= 2:
            span = max(1e-6, ymax - ymin)
            glColor4f(*color)
            glLineWidth(1.5)
            glBegin(GL_LINE_STRIP)
            for idx, val in enumerate(values):
                px = x + (idx / (n_pts - 1)) * w
                t = max(0.0, min(1.0, (val - ymin) / span))
                py = y + h - t * (h - 2) - 1
                glVertex2f(px, py)
            glEnd()
        if cursor is not None and n_pts >= 1:
            frac = 0.0 if n_pts == 1 else max(0, min(n_pts - 1, cursor)) / (n_pts - 1)
            px = x + frac * w
            glColor4f(0.96, 0.97, 1.0, 0.95)
            glLineWidth(1.0)
            glBegin(GL_LINES)
            glVertex2f(px, y + 1)
            glVertex2f(px, y + h - 1)
            glEnd()

    def _mark_hist_range(self, x, y, w, h, n, i0, i1):
        """Shade the generations currently listed, and draw that window on a track."""
        if n <= 0 or w <= 1:
            return
        def frac(i):
            return 0.0 if n <= 1 else max(0.0, min(1.0, i / (n - 1)))
        a = x + frac(i0) * w
        b = x + frac(max(i0, i1)) * w
        span = max(3.0, b - a)
        self._draw_rect(a, y, span, h, (0.55, 0.78, 0.95, 0.16))
        self._draw_rect(a, y, 1, h, (0.75, 0.90, 1.0, 0.85))
        self._draw_rect(a + span - 1, y, 1, h, (0.75, 0.90, 1.0, 0.85))
        ty = y + h + 2
        self._draw_rect(x, ty, w, 4, (0.10, 0.14, 0.20, 1.0))
        self._draw_rect(a, ty, span, 4, (0.55, 0.82, 0.95, 1.0))
        self._range_tracks.append((x, ty - 4, w, 12, n))

    def reset_trace(self, sim):
        """Start a new frame timeline at the simulation's current state."""
        snap = sim.organism_manager.snapshot_state()
        snap["sim_tick"] = int(sim.tick)
        self._frames = [snap]
        self.trace = [self._sample_trace(sim.frame())]
        self.trace_pos = 0
        self._dist_trail = None
        self._dist_state = None

    def _sample_trace(self, data):
        """One viewer tick: (error, cathode, target, anode_a, anode_b)."""
        if not data:
            return (0.0, 0.0, 0.0, 0.0, 0.0)
        err = float(data.get("rmsd", 0.0))
        cathode = float(data.get("cathode", 0.0))
        target = float(data.get("target", 0.0))
        anode_a = float(data.get("anode_a", 0.0))
        anode_b = float(data.get("anode_b", 0.0))
        return (err, cathode, target, anode_a, anode_b)

    def _load_train_panel(self):
        """Read the same constants the canvas sync writes."""
        now = time.time()
        cached = getattr(self, "_train_panel", None)
        if cached is not None and now - getattr(self, "_train_panel_t", 0.0) < 1.0:
            return cached
        self._train_panel_t = now
        view_run = getattr(self, "_view_run", None)
        if view_run:
            panel = self._panel_for_run(view_run)
            self._train_panel = panel
            return panel
        job = getattr(self, "_job_status", None)
        if job and os.path.isfile(job):
            panel = self._panel_from_job(job)
            self._train_panel = panel
            return panel
        panel = {
            "run": "—", "status": "—", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "",
        }
        path = (
            "/Users/preston/.cursor/projects/Users-preston-Desktop-Research/"
            "canvases/cargo-ga-ternary.canvas.tsx"
        )
        try:
            text = open(path, encoding="utf-8").read()
        except OSError:
            self._train_panel = panel
            return panel

        def grab(pat, default, cast=str):
            m = re.search(pat, text)
            return cast(m.group(1)) if m else default

        panel["run"] = grab(r'const RUN_ID = "([^"]*)"', "—")
        panel["status"] = grab(r'const STATUS:.*?= "([^"]*)"', "—")
        panel["gen"] = grab(r"const GENERATION = (\d+)", 0, int)
        panel["total"] = grab(r"const TOTAL_GENERATIONS = (\d+)", 0, int)
        panel["best"] = grab(r"const BEST_FITNESS = ([-\d.]+)", 0.0, float)
        panel["deps"] = grab(r"const BEST_DEPS = ([-\d.]+)", 0.0, float)
        panel["rmsd"] = grab(r"const BEST_RMSD = ([-\d.]+)", 0.0, float)
        panel["pmin"] = grab(r"const POP_MIN = ([-\d.]+)", 0.0, float)
        panel["pmax"] = grab(r"const POP_MAX = ([-\d.]+)", 0.0, float)
        notes = re.search(r'const NOTES =\n  "([^"]*)"', text) or re.search(r'const NOTES = "([^"]*)"', text)
        panel["notes"] = notes.group(1) if notes else ""
        panel["hist"] = [
            (int(g), float(b), float(d), float(r), float(mn), float(mx))
            for g, b, d, r, mn, mx in re.findall(
                r"gen:\s*(\d+),\s*best:\s*([-\d.]+),\s*deps:\s*([-\d.]+),"
                r"\s*rmsd:\s*([-\d.]+),\s*min:\s*([-\d.]+),\s*max:\s*([-\d.]+)",
                text,
            )
        ]
        self._train_panel = panel
        return panel

    def _panel_from_job(self, path):
        panel = {
            "run": "—", "status": "starting", "gen": 0, "total": 0,
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [], "notes": "",
        }
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return panel
        if not isinstance(data, dict):
            return panel
        for key in ("run", "status", "notes"):
            if data.get(key):
                panel[key] = str(data[key])
        if panel["status"] in ("starting", "running") and not _pid_alive(data.get("pid")):
            panel["status"] = "stopped"
        for key in ("gen", "total"):
            if key in data:
                panel[key] = int(data[key])
        for key in ("best", "deps", "rmsd", "pmin", "pmax"):
            if key in data:
                panel[key] = float(data[key])
        hist = []
        for row in data.get("hist") or []:
            if isinstance(row, (list, tuple)) and len(row) >= 6:
                hist.append((int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])))
        panel["hist"] = hist
        return panel

    def _indexed_gens(self, run_id, hist):
        """Best checkpoint of each generation, with a stable gene code."""
        by_gen = {h[0]: h for h in hist}
        now = time.time()
        if getattr(self, "_gen_index_key", None) != run_id or now - getattr(self, "_gen_index_t", 0.0) >= 2.0:
            from es_hyperneat import gene_code_of_file
            rows = []
            if run_id and run_id != "—" and os.path.isdir("data"):
                pat = re.compile(
                    rf"^cnn_(?:es|field)_{re.escape(run_id)}_gen(\d+)_([-\d.]+)\.pt$"
                )
                for name in os.listdir("data"):
                    m = pat.match(name)
                    if not m:
                        continue
                    path = os.path.abspath(os.path.join("data", name))
                    if path not in self._gene_cache:
                        self._gene_cache[path] = gene_code_of_file(path)
                    rows.append({
                        "gen": int(m.group(1)),
                        "fit": float(m.group(2)),
                        "path": path,
                        "gene": self._gene_cache[path],
                    })
            rows.sort(key=lambda r: r["gen"])
            self._gen_index = rows
            self._gen_index_key = run_id
            self._gen_index_t = now
        out = []
        for row in getattr(self, "_gen_index", []):
            h = by_gen.get(row["gen"])
            out.append({
                **row,
                "deps": h[2] if h else 0.0,
                "rmsd": h[3] if h else 0.0,
            })
        return out

    def move_gen(self, delta):
        n = len(getattr(self, "_gen_rows", []))
        if n <= 0:
            return
        self._gen_user_moved = True
        self._gen_follow_sel = True
        self._gen_sel = max(0, min(n - 1, self._gen_sel + delta))

    def scroll_gens(self, delta):
        """Scroll the generation list without moving the selection."""
        self._gen_user_moved = True
        self._gen_follow_sel = False
        self._gen_scroll = int(self._gen_scroll) + int(delta)

    def play_selected(self):
        rows = getattr(self, "_gen_rows", [])
        if not rows:
            return
        row = rows[max(0, min(self._gen_sel, len(rows) - 1))]
        path = row.get("path")
        if not path:
            return
        try:
            cnn = load_cnn_checkpoint(path)
        except Exception as e:
            print(f"Couldn't load {path}: {e}")
            return
        self._playing_path = path
        self.session = infer_library_session(path, None)
        self.gene_label = row["gene"]
        self.model_label = f"gen {row['gen']}  {row['gene']}"
        if self.on_play:
            self.on_play(cnn)
        print(f"Playing gen {row['gen']} gene {row['gene']}")

    def click_train(self, x, y):
        if self.library_open:
            return False
        for hx, hy, hw, hh, idx in self._gen_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                self._gen_user_moved = True
                self._gen_follow_sel = True
                self._gen_sel = idx
                self.play_selected()
                return True
        return False

    def scroll_library(self, delta):
        self._lib_scroll = int(self._lib_scroll) + int(delta)

    def _reset_train_view(self):
        self._train_panel_t = 0.0
        self._gen_index_key = None
        self._gen_index_t = 0.0
        self._gen_sel = 0
        self._gen_scroll = 0
        self._gen_user_moved = False
        self._gen_follow_sel = True
        self._gen_jump_end = True
        self.library_open = False

    def show_job(self, path):
        """Show one job's charts and generations on the training panel."""
        self._job_status = path
        self._view_run = None
        self._reset_train_view()

    def show_run(self, run_id):
        """Show a saved session on the training panel."""
        self._view_run = run_id
        self._reset_train_view()

    def click_library(self, x, y):
        hit = self._train_hit
        if hit is not None and hit[0] <= x <= hit[0] + hit[2] and hit[1] <= y <= hit[1] + hit[3]:
            self._train_request = True
            return True
        hit = self._save_hit
        if hit is not None and hit[0] <= x <= hit[0] + hit[2] and hit[1] <= y <= hit[1] + hit[3]:
            self._save_request = True
            return True
        for hx, hy, hw, hh, action, payload in self._lib_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                if self._lib_edit_id is not None and payload != self._lib_edit_id:
                    self._commit_lib_edit()
                if action in ("tab", "past"):
                    self.library_open = (not self.library_open) if payload == "toggle" else payload == "library"
                    if not self.library_open:
                        self._commit_lib_edit()
                elif action == "stop":
                    self._stop_request = True
                elif action == "newjob":
                    self._new_job_request = True
                elif action == "map":
                    self._map_choice = payload
                    self._map_menu = False
                elif action == "watch":
                    if self._watch_run() is None:
                        self.watching = False
                        self._watch_label = ""
                        self.view_map = None
                    else:
                        self.watching = not self.watching
                        if self.watching:
                            self._gen_user_moved = False
                            self._gen_follow_sel = True
                        else:
                            self._watch_label = ""
                            self.view_map = None
                        self._watch_loaded = None
                        self._watch_poll_t = 0.0
                elif action == "viewjob":
                    self.show_job(payload)
                elif action == "viewrun":
                    self.show_run(payload)
                elif action == "load":
                    self._load_library_id = payload
                elif action == "rename":
                    if payload == self._lib_edit_id:
                        return True
                    entries = self._library_entries()
                    current = next((e for e in entries if e.get("id") == payload), None)
                    self._lib_edit_id = payload
                    self._lib_edit = "" if current is None else str(current.get("name", ""))
                return True
        return False

    def type_lib(self, key):
        """Typed library name. Returns True while a name field is open."""
        if self._lib_edit_id is None:
            return False
        kind, ch = self._key_kind(key)
        if kind == "esc":
            self._lib_edit_id = None
            self._lib_edit = None
            return True
        if kind == "enter":
            self._commit_lib_edit()
            return True
        if kind == "back":
            self._lib_edit = (self._lib_edit or "")[:-1]
            return True
        if kind == "char" and len(self._lib_edit or "") < 40:
            self._lib_edit = (self._lib_edit or "") + ch
        return True

    @staticmethod
    def _key_kind(key):
        if isinstance(key, int):
            if key == 27:
                return "esc", ""
            if key in (13, 10):
                return "enter", ""
            if key in (8, 127):
                return "back", ""
            if 32 <= key < 127:
                return "char", chr(key)
            return "other", ""
        if isinstance(key, str):
            raw = key
        elif isinstance(key, (bytes, bytearray)):
            raw = key.decode("latin-1", "ignore")
        else:
            return "other", ""
        if raw in ("\x1b",):
            return "esc", ""
        if raw in ("\r", "\n"):
            return "enter", ""
        if raw in ("\x08", "\x7f"):
            return "back", ""
        if len(raw) == 1 and raw.isprintable() and raw not in "\r\n\t":
            return "char", raw
        return "other", ""

    def _commit_lib_edit(self):
        if self._lib_edit_id is None:
            return
        name = rename_library_entry(self._lib_edit_id, self._lib_edit or "")
        if self.model_label and self._load_library_id is None:
            for entry in load_library():
                if entry.get("id") == self._lib_edit_id and entry.get("file") == self._playing_path:
                    self.model_label = name
        self._lib_edit_id = None
        self._lib_edit = None
        self._library_cache = None

    def _library_entries(self):
        if self._library_cache is None:
            self._library_cache = load_library()
        return self._library_cache

    def click_range(self, x, y):
        """Jump the generation window by clicking a graph's range track."""
        n_rows = len(getattr(self, "_gen_rows", []))
        if n_rows <= 0:
            return False
        for rx, ry, rw, rh, n_pts in getattr(self, "_range_tracks", []):
            if rx <= x <= rx + rw and ry <= y <= ry + rh and rw > 1 and n_pts > 1:
                hist_i = int(round((x - rx) / rw * (n_pts - 1)))
                row_i = self._hist_row_index(hist_i)
                vis = 10
                self._gen_user_moved = True
                self._gen_follow_sel = False
                self._gen_scroll = max(0, min(n_rows - 1, row_i - vis // 2))
                return True
        return False

    def _hist_row_index(self, hist_i):
        mapping = getattr(self, "_hist_to_row", [])
        if not mapping:
            return 0
        hist_i = max(0, min(len(mapping) - 1, int(hist_i)))
        return mapping[hist_i]

    def toggle_pause(self):
        self.paused = not self.paused

    def request_step(self, direction):
        """+1 forward, -1 backward. Stepping pauses playback."""
        self.paused = True
        self._step = 1 if direction > 0 else -1

    def scrub_at(self, x):
        rect = self._scrub_rect
        n = len(self._frames)
        if rect is None or n <= 0:
            return False
        sx, _sy, sw, _sh = rect
        if sw <= 1:
            return False
        t = max(0.0, min(1.0, (x - sx) / sw))
        self._scrub_to = int(round(t * (n - 1)))
        self.paused = True
        return True

    def scrub_press(self, x, y):
        rect = self._scrub_rect
        if rect is None:
            return False
        sx, sy, sw, sh = rect
        if sx <= x <= sx + sw and sy - 8 <= y <= sy + sh + 8:
            return self.scrub_at(x)
        return False

    def anode_press(self, x, y):
        for sx, sy, sw, sh, idx in getattr(self, "_anode_sliders", []):
            if sx - 6 <= x <= sx + sw + 6 and sy - 10 <= y <= sy + sh + 10:
                self._dragging_anode = idx
                return self.anode_drag(x)
        return False

    def anode_drag(self, x):
        idx = getattr(self, "_dragging_anode", None)
        if idx is None:
            return False
        for sx, _sy, sw, _sh, s_idx in getattr(self, "_anode_sliders", []):
            if s_idx == idx and sw > 1:
                t = max(0.0, min(1.0, (x - sx) / float(sw)))
                r = float(DRIVE_RANGE)
                val = round((t * 2.0 - 1.0) * r, 2)
                if abs(val) < 0.015:
                    val = 0.0
                a, b = getattr(self, "_anode_drive", (0.5, -0.25))
                self._anode_drive = (val, b) if idx == 0 else (a, val)
                self._drive_request = self._anode_drive
                self._hud_t = 0.0
                return True
        return False

    def click_transport(self, x, y):
        for hx, hy, hw, hh, action in self._transport_hits:
            if hx <= x <= hx + hw and hy <= y <= hy + hh:
                if action == "play":
                    self.toggle_pause()
                elif action == "back":
                    self.request_step(-1)
                elif action == "fwd":
                    self.request_step(1)
                elif action.startswith("spd"):
                    self.speed = float(action[3:])
                elif action == "cplus":
                    self._cargo_delta += 1
                    self.paused = True
                elif action == "cminus":
                    self._cargo_delta -= 1
                    self.paused = True
                elif action == "restart":
                    self._restart = True
                elif action == "rate-":
                    self._rate_edit = None
                    self.cargo_per_frame = max(0.0, round(self.cargo_per_frame - 0.25, 2))
                elif action == "rate+":
                    self._rate_edit = None
                    self.cargo_per_frame = min(24.0, round(self.cargo_per_frame + 0.25, 2))
                elif action == "rateedit":
                    self._rate_edit = ""
                return True

    def type_rate(self, key):
        """Typed cargo/frame value. Returns True while the field is open."""
        if self._rate_edit is None:
            return False
        if key == 27:
            self._rate_edit = None
            return True
        if key in (b"\r", b"\n"):
            self._commit_rate_edit()
            return True
        if key in (8, 127, b"\x08", b"\x7f"):
            self._rate_edit = self._rate_edit[:-1]
            return True
        ch = key.decode("ascii", "ignore") if isinstance(key, (bytes, bytearray)) else ""
        if len(ch) == 1 and (ch.isdigit() or (ch == "." and "." not in self._rate_edit)):
            if len(self._rate_edit) < 6:
                self._rate_edit += ch
        return True

    def _commit_rate_edit(self):
        text = (self._rate_edit or "").strip()
        self._rate_edit = None
        if not text or text == ".":
            return
        try:
            value = float(text)
        except ValueError:
            return
        self.cargo_per_frame = max(0.0, min(24.0, value))

    def _render_transport(self, anode_a=0.5, anode_b=-0.25):
        self._anode_drive = (float(anode_a), float(anode_b))
        panel = (0.05, 0.065, 0.095, 1.0)
        edge = (0.16, 0.22, 0.32, 1.0)
        panel_y = self.top_margin + self.render_size
        window_height = self.render_size + self.top_margin + self.bottom_margin
        self._draw_rect(self.left_margin, panel_y, self.render_size, max(0, window_height - panel_y), panel)
        self._draw_rect(self.left_margin, panel_y, self.render_size, 1, edge)
        track_x = self.left_margin + 20
        track_w = max(40, self.render_size - 40)
        track_y = self.top_margin + self.render_size + 16
        track_h = 8
        self._scrub_rect = (track_x, track_y, track_w, track_h)
        self._draw_rect(track_x, track_y, track_w, track_h, (0.12, 0.16, 0.22, 1.0))
        n = max(1, len(self._frames))
        frac = 0.0 if n <= 1 else max(0, min(n - 1, self.trace_pos)) / (n - 1)
        self._draw_rect(track_x, track_y, max(2, track_w * frac), track_h, (0.25, 0.72, 0.86, 1.0))
        knob_x = track_x + track_w * frac - 5
        self._draw_rect(knob_x, track_y - 4, 10, track_h + 8, (0.94, 0.96, 1.0, 1.0))
        bw, bh, gap = 108, 36, 10
        total = bw * 3 + gap * 2
        x = self.left_margin + max(0, (self.render_size - total) // 2)
        y = track_y + 20
        labels = (
            ("< STEP", "back"),
            ("PLAY" if self.paused else "PAUSE", "play"),
            ("STEP >", "fwd"),
        )
        self._transport_hits = []
        for i, (label, action) in enumerate(labels):
            bx = x + i * (bw + gap)
            if action == "play" and self.paused:
                fill = (0.14, 0.32, 0.22, 1.0)
                ink = (0.45, 0.95, 0.62, 1.0)
            else:
                fill = (0.10, 0.14, 0.20, 1.0)
                ink = (0.88, 0.93, 0.98, 1.0)
            self._draw_rect(bx, y, bw, bh, fill)
            self._draw_border(bx, y, bw, bh, (0.28, 0.40, 0.52, 1.0))
            self._text(bx + 22, y + 23, label, ink, max_chars=10)
            self._transport_hits.append((bx, y, bw, bh, action))
        speeds = ((1.0, "1x"), (0.5, "0.5x"), (0.25, "0.25x"))
        sw, sh = 72, 28
        sy = y + bh + 8
        sx = self.left_margin + max(0, (self.render_size - (sw * 3 + gap * 2)) // 2)
        for i, (rate, label) in enumerate(speeds):
            bx = sx + i * (sw + gap)
            on = abs(self.speed - rate) < 1e-6
            fill = (0.14, 0.28, 0.40, 1.0) if on else (0.10, 0.14, 0.20, 1.0)
            ink = (0.55, 0.88, 1.0, 1.0) if on else (0.70, 0.78, 0.88, 1.0)
            self._draw_rect(bx, sy, sw, sh, fill)
            self._draw_border(bx, sy, sw, sh, (0.28, 0.40, 0.52, 1.0))
            self._text(bx + 16, sy + 18, label, ink, max_chars=6)
            self._transport_hits.append((bx, sy, sw, sh, f"spd{rate}"))

        # Anode A and Anode B sliders (-1.00 .. +1.00)
        self._anode_sliders = []
        ch_btn = 32
        lbl_w = 72
        val_w = 54
        sl_x = track_x + lbl_w
        sl_w = max(80, track_w - lbl_w - val_w)
        sl_h = 8
        cy = sy + sh + 12
        for idx, (name, val, col) in enumerate((
            ("ANODE A", float(anode_a), (0.35, 0.92, 0.96, 1.0)),
            ("ANODE B", float(anode_b), (0.95, 0.55, 0.15, 1.0)),
        )):
            ry_row = cy + idx * (ch_btn + 6)
            bar_y = ry_row + (ch_btn - sl_h) // 2
            self._text(track_x, ry_row + 20, name, col, max_chars=10)
            self._draw_rect(sl_x, bar_y, sl_w, sl_h, (0.12, 0.16, 0.22, 1.0))
            mid_x = sl_x + sl_w * 0.5
            self._draw_rect(mid_x - 1, bar_y - 3, 2, sl_h + 6, (0.32, 0.40, 0.50, 1.0))
            r = max(1e-6, float(DRIVE_RANGE))
            t = max(0.0, min(1.0, (val / r + 1.0) * 0.5))
            pos_x = sl_x + sl_w * t
            fill_x = min(mid_x, pos_x)
            fill_w = max(2.0, abs(pos_x - mid_x))
            self._draw_rect(fill_x, bar_y, fill_w, sl_h, col)
            self._draw_rect(pos_x - 5, bar_y - 5, 10, sl_h + 10, (0.94, 0.96, 1.0, 1.0))
            self._text(sl_x + sl_w + 10, ry_row + 20, f"{val:+.2f}", (0.92, 0.95, 1.0, 1.0), max_chars=7)
            self._anode_sliders.append((sl_x, bar_y, sl_w, sl_h, idx))

        ry = cy + 2 * (ch_btn + 6) + 6
        rw = min(track_w, 308)
        cx = self.left_margin + max(0, (self.render_size - rw) // 2)
        self._draw_rect(cx, ry, rw, ch_btn, (0.22, 0.14, 0.16, 1.0))
        self._draw_border(cx, ry, rw, ch_btn, (0.55, 0.32, 0.36, 1.0))
        self._text(cx + rw // 2 - 64, ry + 21, "RESTART EPISODE", (0.98, 0.78, 0.72, 1.0), max_chars=18)
        self._transport_hits.append((cx, ry, rw, ch_btn, "restart"))

    def lattice_cell(self, x, y):
        """Window pixel to lattice cell. Tensor y=0 is the bottom row on screen."""
        px = x - self.left_margin
        py = y - self.top_margin
        if px < 0 or py < 0 or px >= self.render_size or py >= self.render_size:
            return None
        scale = max(1, int(PIXEL_SCALE_FACTOR))
        cx = min(self.world_size - 1, int(px // scale))
        cy_top = min(self.world_size - 1, int(py // scale))
        return (cx, self.world_size - 1 - cy_top)

    def _reap_children(self):
        """Reap finished subprocesses spawned by this viewer without coupling state."""
        jobs = getattr(self, "_train_jobs", None)
        if not jobs:
            return
        self._train_jobs = [
            job for job in jobs
            if job.get("proc") is not None and job["proc"].poll() is None
        ]

    def _live_jobs(self, force=False):
        """Running training jobs discovered from data/jobs/*.json (decoupled from viewer)."""
        self._reap_children()
        now = time.time()
        if not force and now - getattr(self, "_live_jobs_t", 0.0) < 0.5:
            return list(getattr(self, "_live_jobs_cache", []))
        folder = os.path.join("data", "jobs")
        live = []
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if not name.endswith(".json"):
                    continue
                path = os.path.abspath(os.path.join(folder, name))
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(data, dict):
                    continue
                status = str(data.get("status") or "").lower()
                pid = data.get("pid")
                if status not in ("starting", "running") or not _pid_alive(pid):
                    continue
                try:
                    mtime = os.path.getmtime(path)
                except OSError:
                    mtime = 0
                live.append({
                    "run": str(data.get("run") or "…"),
                    "gen": int(data.get("gen") or 0),
                    "total": int(data.get("total") or 0),
                    "source": str(data.get("source") or status),
                    "map": str(data.get("map") or ""),
                    "best": float(data.get("best") or 0.0),
                    "status_path": path,
                    "pid": int(pid),
                    "mtime": mtime,
                })
        live.sort(key=lambda job: job["mtime"])
        self._live_jobs_cache = live
        self._live_jobs_t = now
        return list(live)

    def _panel_for_run(self, run_id):
        """Training panel for a finished run: its job file, else its checkpoints."""
        folder = os.path.join("data", "jobs")
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                if not name.endswith(".json"):
                    continue
                path = os.path.join(folder, name)
                panel = self._panel_from_job(path)
                if panel.get("run") == run_id and panel.get("run") not in ("", "—", "…"):
                    return panel
        rows = self._indexed_gens(run_id, [])
        hist = [(r["gen"], r["fit"], r["deps"], r["rmsd"], r["fit"], r["fit"]) for r in rows]
        best = max((r["fit"] for r in rows), default=0.0)
        last = rows[-1]["gen"] if rows else 0
        return {
            "run": run_id, "status": "done", "gen": last, "total": last,
            "best": best, "deps": rows[-1]["deps"] if rows else 0.0,
            "rmsd": rows[-1]["rmsd"] if rows else 0.0,
            "pmin": best, "pmax": best, "hist": hist, "notes": "",
        }

    def _past_jobs(self):
        """Finished job files, newest first. Live jobs stay in the running group."""
        folder = os.path.join("data", "jobs")
        if not os.path.isdir(folder):
            return []
        live = {job["status_path"] for job in self._live_jobs() if job.get("status_path")}
        found = []
        for name in os.listdir(folder):
            if not name.endswith(".json"):
                continue
            path = os.path.abspath(os.path.join(folder, name))
            if path in live:
                continue
            panel = self._panel_from_job(path)
            run = panel.get("run") or ""
            if run in ("", "—", "…"):
                continue
            try:
                mtime = os.path.getmtime(path)
            except OSError:
                mtime = 0
            found.append({
                "run": run,
                "gen": panel["gen"],
                "total": panel["total"],
                "source": panel["status"],
                "status_path": path,
                "best": panel["best"],
                "mtime": mtime,
            })
        found.sort(key=lambda job: job["mtime"], reverse=True)
        return found

    def _watch_run(self):
        """Run id of the selected live job, else the newest live job."""
        live = self._live_jobs()
        selected = getattr(self, "_job_status", None)
        if selected:
            sel_abs = os.path.abspath(selected)
            for job in live:
                if job.get("status_path") == sel_abs:
                    run = str(job.get("run") or "")
                    if run not in ("", "…"):
                        return run
        for job in reversed(live):
            run = str(job.get("run") or "")
            if run not in ("", "…"):
                return run
        return None

    def _library_rows(self):
        """Running jobs first, then saved models grouped by training session."""
        rows = []
        live = self._live_jobs()
        if live:
            rows.append(("header", "running", len(live), "live"))
            for job in live:
                rows.append(("job", job))
        past = self._past_jobs()
        if past:
            rows.append(("header", "past", len(past), "past"))
            for job in past:
                rows.append(("job", job))
        groups = {}
        order = []
        for entry in self._library_entries():
            session = entry.get("session") or infer_library_session(None, entry.get("name"))
            if session not in groups:
                groups[session] = []
                order.append(session)
            groups[session].append(entry)
        for session in order:
            rows.append(("header", session, len(groups[session]), "saved"))
            for entry in groups[session]:
                rows.append(("model", entry))
        return rows

    def _render_library_list(self, x0, pw, window_height):
        pad = 14
        cw = pw - 2 * pad
        lbl = (0.48, 0.58, 0.72, 1.0)
        val = (0.92, 0.95, 1.0, 1.0)
        rows = self._library_rows()
        if not rows:
            self._text(x0 + pad + 10, 98, "Nothing saved yet. SAVE stores this model.", lbl, max_chars=48)
            return
        header_h, row_h = 28, 44
        def row_px(row):
            return header_h if row[0] == "header" else row_h
        bottom = window_height - 16
        self._lib_scroll = max(0, min(max(0, len(rows) - 1), int(self._lib_scroll)))
        y = 76
        start = self._lib_scroll
        drawn = 0
        for i in range(start, len(rows)):
            kind_h = row_px(rows[i])
            if drawn and y + kind_h > bottom:
                break
            row = rows[i]
            if row[0] == "header":
                session, count = row[1], row[2]
                kind = row[3] if len(row) > 3 else "saved"
                if kind == "live":
                    accent = (0.45, 0.75, 0.95, 1.0)
                    tally = f"{count} running"
                elif kind == "past":
                    accent = (0.72, 0.62, 0.38, 1.0)
                    tally = f"{count} past"
                else:
                    accent = (0.45, 0.78, 0.55, 1.0)
                    tally = f"{count} saved"
                    self._lib_hits.append((x0 + pad, y, cw, header_h, "viewrun", session))
                self._draw_rect(x0 + pad, y + 8, 3, 14, accent)
                self._text(x0 + pad + 12, y + 20, str(session), val, max_chars=18, font=glut.GLUT_BITMAP_9_BY_15)
                self._text(x0 + pad + 150, y + 20, tally, lbl, max_chars=16)
            elif row[0] == "job":
                job = row[1]
                self._draw_rect(x0 + pad + 12, y, cw - 12, row_h - 6, (0.10, 0.14, 0.22, 1.0))
                self._draw_border(x0 + pad + 12, y, cw - 12, row_h - 6, (0.35, 0.55, 0.78, 1.0))
                title = job["run"] if job["run"] not in ("", "…") else "starting"
                self._text(x0 + pad + 24, y + 18, title, (0.70, 0.88, 1.0, 1.0), max_chars=18)
                detail = f"gen {job['gen']}/{job['total']}"
                if job.get("best"):
                    detail += f"  {job['best']:.2f}"
                if job.get("source"):
                    detail += f"  {job['source']}"
                self._text(x0 + pad + 24, y + 34, detail, lbl, max_chars=40)
                if job.get("status_path"):
                    self._lib_hits.append((x0 + pad + 12, y, cw - 12, row_h - 6, "viewjob", job["status_path"]))
            else:
                entry = row[1]
                self._draw_rect(x0 + pad + 12, y, cw - 12, row_h - 6, (0.08, 0.105, 0.155, 1.0))
                self._draw_border(x0 + pad + 12, y, cw - 12, row_h - 6, (0.16, 0.22, 0.32, 1.0))
                name = str(entry.get("name", "model"))
                if len(name) > 36:
                    name = name[:35] + "~"
                gene = str(entry.get("gene", "—"))
                self._text(x0 + pad + 24, y + 18, name, val, max_chars=36)
                self._text(x0 + pad + 24, y + 34, gene, lbl, max_chars=24)
                self._lib_hits.append((x0 + pad + 12, y, cw - 12, row_h - 6, "load", entry.get("id")))
            y += kind_h
            drawn += 1
        if len(rows) > drawn:
            track_x = x0 + pw - 8
            track_y = 76
            track_h = max(20, bottom - track_y)
            self._draw_rect(track_x, track_y, 4, track_h, (0.12, 0.16, 0.22, 1.0))
            thumb_h = max(14.0, track_h * drawn / len(rows))
            span = max(1, len(rows) - drawn)
            thumb_y = track_y + (track_h - thumb_h) * (start / span)
            self._draw_rect(track_x, thumb_y, 4, thumb_h, (0.55, 0.78, 0.92, 1.0))

    def _render_map_menu(self, x0, pw, window_height):
        pad = 14
        cw = pw - 2 * pad
        lbl = (0.48, 0.58, 0.72, 1.0)
        val = (0.92, 0.95, 1.0, 1.0)
        self._text(x0 + pad + 10, 78, "CHOOSE A MAP", val, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15)
        y = 96
        row_h = 52
        for spec in train_map_specs():
            if y + row_h > window_height - 16:
                break
            apart = int(round(2 * float(spec["radius"])))
            if len(spec["pads"]) >= 4:
                blurb = "north, east, south, west"
            else:
                blurb = f"east and west, {apart} cells apart"
            self._draw_rect(x0 + pad, y, cw, row_h - 8, (0.08, 0.105, 0.155, 1.0))
            self._draw_border(x0 + pad, y, cw, row_h - 8, (0.28, 0.40, 0.52, 1.0))
            self._text(x0 + pad + 14, y + 18, spec["name"], val, max_chars=24, font=glut.GLUT_BITMAP_9_BY_15)
            self._text(x0 + pad + 14, y + 36, blurb, lbl, max_chars=36)
            self._lib_hits.append((x0 + pad, y, cw, row_h - 8, "map", spec["id"]))
            y += row_h

    def _render_train_panel(self, window_width, window_height):
        x0 = self.left_margin + self.render_size
        pw = self.right_margin
        if pw < 80:
            return
        pad = 14
        cw = pw - 2 * pad
        panel = self._load_train_panel()
        lbl = (0.48, 0.58, 0.72, 1.0)
        val = (0.92, 0.95, 1.0, 1.0)
        self._draw_rect(x0, 0, pw, window_height, (0.05, 0.065, 0.095, 1.0))
        self._draw_rect(x0, 0, 1, window_height, (0.16, 0.22, 0.32, 1.0))
        self._lib_hits = []
        self._draw_rect(x0 + pad, 14, 3, 30, (0.45, 0.78, 0.45, 1.0))
        self._text(x0 + pad + 10, 27, "TRAINING", val, max_chars=16, font=glut.GLUT_BITMAP_9_BY_15)
        status = str(panel["status"]).upper()
        if status == "DONE":
            status_col = (0.30, 0.92, 0.60, 1.0)
        elif status == "STOPPED":
            status_col = (0.95, 0.45, 0.42, 1.0)
        else:
            status_col = (0.45, 0.75, 0.95, 1.0)
        self._text(x0 + pw - 70, 27, status, status_col, max_chars=10)
        self._text(x0 + pad + 10, 44, f"run {panel['run']}", lbl, max_chars=40)
        btn_w, btn_h = 104, 20
        btn_x, btn_y = x0 + pw - pad - btn_w, 46
        new_w = 84
        new_x = btn_x - 8 - new_w
        self._draw_rect(new_x, btn_y, new_w, btn_h, (0.12, 0.24, 0.20, 1.0))
        self._draw_border(new_x, btn_y, new_w, btn_h, (0.30, 0.68, 0.50, 1.0))
        self._text(new_x + 12, btn_y + 14, "NEW JOB", (0.58, 0.96, 0.76, 1.0), max_chars=10)
        self._lib_hits.append((new_x, btn_y, new_w, btn_h, "newjob", None))
        watch_w = 88
        training_live = bool(self._live_jobs())
        if training_live:
            stop_w = 64
            stop_x = new_x - 8 - stop_w
            self._draw_rect(stop_x, btn_y, stop_w, btn_h, (0.32, 0.12, 0.14, 1.0))
            self._draw_border(stop_x, btn_y, stop_w, btn_h, (0.90, 0.35, 0.38, 1.0))
            self._text(stop_x + 12, btn_y + 14, "STOP", (1.0, 0.62, 0.58, 1.0), max_chars=6)
            self._lib_hits.append((stop_x, btn_y, stop_w, btn_h, "stop", None))
        if training_live:
            watch_x = new_x - 8 - 64 - 8 - watch_w
            if self.watching:
                self._draw_rect(watch_x, btn_y, watch_w, btn_h, (0.14, 0.22, 0.32, 1.0))
                self._draw_border(watch_x, btn_y, watch_w, btn_h, (0.55, 0.82, 0.95, 1.0))
                watch_ink = (0.92, 0.96, 1.0, 1.0)
                watch_label = "UNWATCH"
                watch_tx = watch_x + 12
            else:
                self._draw_rect(watch_x, btn_y, watch_w, btn_h, (0.08, 0.105, 0.155, 1.0))
                self._draw_border(watch_x, btn_y, watch_w, btn_h, (0.28, 0.40, 0.52, 1.0))
                watch_ink = (0.70, 0.82, 0.94, 1.0)
                watch_label = "WATCH"
                watch_tx = watch_x + 20
            self._text(watch_tx, btn_y + 14, watch_label, watch_ink, max_chars=10)
            self._lib_hits.append((watch_x, btn_y, watch_w, btn_h, "watch", None))
        if self.library_open:
            self._draw_rect(btn_x, btn_y, btn_w, btn_h, (0.14, 0.22, 0.32, 1.0))
            self._draw_border(btn_x, btn_y, btn_w, btn_h, (0.55, 0.82, 0.95, 1.0))
            ink = (0.92, 0.96, 1.0, 1.0)
        else:
            self._draw_rect(btn_x, btn_y, btn_w, btn_h, (0.08, 0.105, 0.155, 1.0))
            self._draw_border(btn_x, btn_y, btn_w, btn_h, (0.28, 0.40, 0.52, 1.0))
            ink = (0.70, 0.82, 0.94, 1.0)
        self._text(btn_x + 16, btn_y + 14, "ALL RUNS", ink, max_chars=12)
        self._lib_hits.append((btn_x, btn_y, btn_w, btn_h, "past", "toggle"))
        if self._map_menu and not self.library_open:
            self._gen_hits = []
            self._range_tracks = []
            self._render_map_menu(x0, pw, window_height)
            return
        if self.library_open:
            self._gen_hits = []
            self._range_tracks = []
            self._render_library_list(x0, pw, window_height)
            return

        y = 76
        card_h = 118
        self._draw_rect(x0 + pad, y, cw, card_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, card_h, (0.16, 0.22, 0.32, 1.0))
        col2 = x0 + pad + cw // 2 + 4
        self._text(x0 + pad + 10, y + 18, "GENERATION", lbl, max_chars=14)
        self._text(x0 + pad + 10, y + 36, f"{panel['gen']}/{panel['total']}", val, max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(col2, y + 18, "BEST SCORE", lbl, max_chars=16)
        self._text(col2, y + 36, f"{panel['best']:.3f}", (0.30, 0.92, 0.60, 1.0), max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(x0 + pad + 10, y + 62, "MSE", lbl, max_chars=14)
        self._text(x0 + pad + 10, y + 80, f"{panel['deps']:.4f}", val, max_chars=14)
        self._text(col2, y + 62, "ERROR", lbl, max_chars=14)
        self._text(col2, y + 80, f"{panel['rmsd']:.3f}", (0.98, 0.82, 0.35, 1.0), max_chars=14)
        self._text(x0 + pad + 10, y + 100, f"silent field {_silent_baseline_score():.3f}", lbl, max_chars=36)

        hist = panel["hist"]
        best_s = [h[1] for h in hist]
        deps_s = [h[2] for h in hist]
        rmsd_s = [h[3] for h in hist]
        rows_for_range = self._indexed_gens(panel["run"], hist)
        self._gen_rows = rows_for_range
        if self.watching and rows_for_range and panel["run"] == self._watch_run():
            self._gen_sel = len(rows_for_range) - 1
            self._gen_follow_sel = True
            self._gen_user_moved = False
            self._gen_jump_end = False
        elif rows_for_range and getattr(self, "_gen_jump_end", False):
            self._gen_sel = len(rows_for_range) - 1
            self._gen_scroll = max(0, len(rows_for_range) - 10)
            self._gen_follow_sel = True
            self._gen_jump_end = False
        elif rows_for_range and self._playing_path:
            for i, row in enumerate(rows_for_range):
                if row["path"] == self._playing_path:
                    if self._gen_sel != i and not getattr(self, "_gen_user_moved", False):
                        self._gen_sel = i
                        self._gen_follow_sel = True
                    break
        if rows_for_range:
            self._gen_sel = max(0, min(len(rows_for_range) - 1, self._gen_sel))
        gen_to_row = {row["gen"]: i for i, row in enumerate(rows_for_range)}
        self._hist_to_row = [gen_to_row.get(h[0], 0) for h in hist]
        vis = 10
        n_rows = len(rows_for_range)
        max_scroll = max(0, n_rows - vis)
        if getattr(self, "_gen_follow_sel", True) and n_rows:
            if self._gen_sel < self._gen_scroll:
                self._gen_scroll = self._gen_sel
            if self._gen_sel >= self._gen_scroll + vis:
                self._gen_scroll = self._gen_sel - vis + 1
        self._gen_scroll = max(0, min(max_scroll, int(self._gen_scroll)))
        shown_range = rows_for_range[self._gen_scroll:self._gen_scroll + vis]
        hist_index = {h[0]: i for i, h in enumerate(hist)}
        if shown_range and hist:
            i0 = hist_index.get(shown_range[0]["gen"], 0)
            i1 = hist_index.get(shown_range[-1]["gen"], len(hist) - 1)
        else:
            i0, i1 = 0, max(0, len(hist) - 1)
        self._range_tracks = []

        y = 204
        fit_h = 168
        self._draw_rect(x0 + pad, y, cw, fit_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, fit_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 10, y + 16, "SCORE", lbl, max_chars=16)
        self._text(x0 + pad + 130, y + 16, "score", (0.20, 0.82, 0.95, 1.0), max_chars=6)
        self._text(x0 + pad + 200, y + 16, "silent", (0.98, 0.82, 0.35, 1.0), max_chars=8)
        gx, gy, gw, gh = x0 + pad + 10, y + 26, cw - 20, fit_h - 44
        if best_s:
            # Score per generation against the do-nothing field (gold line).
            # Above the gold line the field computes the difference; below it, it does not.
            silent_ref = _silent_baseline_score()
            lo = min(best_s + [silent_ref])
            hi = max(best_s + [silent_ref])
            pad_y = 0.05 * (hi - lo + 1e-6)
            self._sparkline(gx, gy, gw, gh, [silent_ref] * len(best_s), lo - pad_y, hi + pad_y,
                            (0.98, 0.82, 0.35, 0.9))
            self._sparkline(gx, gy, gw, gh, best_s, lo - pad_y, hi + pad_y,
                            (0.20, 0.82, 0.95, 0.95), fill_bg=False)
            self._mark_hist_range(gx, gy, gw, gh, len(best_s), i0, i1)

        y += fit_h + 10
        half = (cw - 8) // 2
        box_h = 110
        self._draw_rect(x0 + pad, y, half, box_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, half, box_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 8, y + 16, "MSE (LOSS)", lbl, max_chars=12)
        if deps_s:
            dx, dy, dw, dh = x0 + pad + 8, y + 24, half - 16, box_h - 42
            dmax = max(0.05, max(deps_s) * 1.1)
            self._sparkline(dx, dy, dw, dh, deps_s, 0.0, dmax, (0.30, 0.92, 0.60, 0.95))
            self._mark_hist_range(dx, dy, dw, dh, len(deps_s), i0, i1)
        rx = x0 + pad + half + 8
        self._draw_rect(rx, y, half, box_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(rx, y, half, box_h, (0.16, 0.22, 0.32, 1.0))
        self._text(rx + 8, y + 16, "MEAN ERROR", lbl, max_chars=12)
        if rmsd_s:
            mx, my, mw, mh = rx + 8, y + 24, half - 16, box_h - 42
            emax = max(0.05, max(rmsd_s) * 1.1)
            self._sparkline(mx, my, mw, mh, rmsd_s, 0.0, emax, (0.98, 0.82, 0.35, 0.95))
            self._mark_hist_range(mx, my, mw, mh, len(rmsd_s), i0, i1)

        y += box_h + 10
        rows = rows_for_range
        shown = rows[self._gen_scroll:self._gen_scroll + vis]
        table_h = 36 + 18 * vis
        self._draw_rect(x0 + pad, y, cw, table_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, table_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 10, y + 16, "CHECKPOINTS", lbl, max_chars=14)
        if rows:
            g0 = shown[0]["gen"] if shown else rows[0]["gen"]
            g1 = shown[-1]["gen"] if shown else rows[-1]["gen"]
            self._text(x0 + pad + 130, y + 16, f"gen {g0}–{g1}  scroll", (0.42, 0.52, 0.66, 1.0), max_chars=24)
        else:
            self._text(x0 + pad + 130, y + 16, "click or arrows + Enter", (0.42, 0.52, 0.66, 1.0), max_chars=28)
        self._gen_hits = []
        for i, row in enumerate(shown):
            idx = self._gen_scroll + i
            yy = y + 28 + i * 18
            self._gen_hits.append((x0 + pad + 4, yy - 12, cw - 22, 18, idx))
            if idx == self._gen_sel:
                self._draw_rect(x0 + pad + 4, yy - 12, cw - 22, 17, (0.14, 0.22, 0.32, 1.0))
            playing = row.get("path") and row["path"] == self._playing_path
            mark = (0.30, 0.92, 0.60, 1.0) if playing else val
            self._text(x0 + pad + 10, yy, f"{row['gen']:>3}", mark, max_chars=4)
            self._text(x0 + pad + 48, yy, row["gene"], mark, max_chars=12)
            self._text(x0 + pad + 168, yy, f"{row['fit']:.3f}", val, max_chars=8)
            self._text(x0 + pad + 250, yy, f"mse {row['deps']:.3f}", lbl, max_chars=10)
            self._text(x0 + pad + 330, yy, f"r {row['rmsd']:.2f}", (0.98, 0.82, 0.35, 1.0), max_chars=8)
        if len(rows) > vis:
            track_x = x0 + pad + cw - 10
            track_y = y + 26
            track_h = 18 * vis - 4
            self._draw_rect(track_x, track_y, 4, track_h, (0.12, 0.16, 0.22, 1.0))
            thumb_h = max(14.0, track_h * vis / len(rows))
            span = max(1, len(rows) - vis)
            thumb_y = track_y + (track_h - thumb_h) * (self._gen_scroll / span)
            self._draw_rect(track_x, thumb_y, 4, thumb_h, (0.55, 0.78, 0.92, 1.0))

        y += table_h + 14
        if panel["notes"] and y + 28 <= window_height:
            note = panel["notes"]
            width_chars = max(20, cw // 8)
            self._text(x0 + pad, y + 12, note[:width_chars], (0.42, 0.52, 0.66, 1.0), max_chars=width_chars)
            if len(note) > width_chars and y + 28 <= window_height:
                self._text(x0 + pad, y + 26, note[width_chars: 2 * width_chars], (0.42, 0.52, 0.66, 1.0), max_chars=width_chars)

    def render_debug_info(self, simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger=None):
        if not self.debug_text_enabled:
            return
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        window_width = self.render_size + self.left_margin + self.right_margin
        window_height = self.render_size + self.top_margin + self.bottom_margin
        glViewport(0, 0, window_width, window_height)
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, window_width, window_height, 0, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        pw = self.left_margin
        pad = 14
        cw = pw - 2 * pad  # 272px card width (<= 31 chars @ 8px)

        # Panel background + subtle right divider
        self._draw_rect(0, 0, pw, window_height, (0.05, 0.065, 0.095, 1.0))
        self._draw_rect(pw - 1, 0, 1, window_height, (0.16, 0.22, 0.32, 1.0))

        # Header
        self._draw_rect(pad, 14, 3, 30, (0.18, 0.85, 0.95, 1.0))
        self._text(pad + 10, 27, "FIELD LATTICE", (0.92, 0.96, 1.0, 1.0), max_chars=24, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(pad + 10, 44, f"GENE {self.gene_label}", (0.55, 0.95, 0.72, 1.0), max_chars=24, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(pad + 10, 60, self.model_label, (0.50, 0.64, 0.80, 1.0), max_chars=32)
        save_x = pw - pad - 58
        train_x = save_x - 8 - 64
        training = bool(self._live_jobs())
        if training:
            self._text(train_x, 40, "TRAINING", (0.55, 0.82, 1.0, 1.0), max_chars=10)
        else:
            self._text(train_x, 40, "IDLE", (0.48, 0.58, 0.72, 1.0), max_chars=8)
        self._draw_rect(train_x, 46, 64, 20, (0.24, 0.12, 0.36, 1.0))
        self._draw_border(train_x, 46, 64, 20, (0.68, 0.40, 0.95, 1.0))
        self._text(train_x + 10, 60, "TRAIN", (0.86, 0.68, 1.0, 1.0), max_chars=8)
        self._train_hit = (train_x, 46, 64, 20)
        self._draw_rect(save_x, 46, 56, 20, (0.12, 0.24, 0.20, 1.0))
        self._draw_border(save_x, 46, 56, 20, (0.30, 0.62, 0.48, 1.0))
        self._text(save_x + 10, 60, "SAVE", (0.55, 0.95, 0.72, 1.0), max_chars=6)
        self._save_hit = (save_x, 46, 56, 20)

        # Extract live telemetry
        fps = logger.get_fps() if logger else 0.0
        rmsd = float(simulation_data.get('rmsd', 0.0)) if simulation_data else 0.0
        cathode = float(simulation_data.get('cathode', 0.0)) if simulation_data else 0.0
        target = float(simulation_data.get('target', 0.0)) if simulation_data else 0.0
        anode_a = float(simulation_data.get('anode_a', 0.0)) if simulation_data else 0.0
        anode_b = float(simulation_data.get('anode_b', 0.0)) if simulation_data else 0.0
        tick = int(simulation_data.get('tick', 0)) if simulation_data else 0
        err_vals = [t[0] for t in self.trace]
        cathode_vals = [t[1] for t in self.trace]
        target_vals = [t[2] for t in self.trace]
        anode_a_vals = [t[3] if len(t) > 3 else 0.0 for t in self.trace]
        anode_b_vals = [t[4] if len(t) > 4 else 0.0 for t in self.trace]
        cursor = self.trace_pos

        # Telemetry card (2x2 metric grid)
        y = 76
        card_h = 92
        self._draw_rect(pad, y, cw, card_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, card_h, (0.16, 0.22, 0.32, 1.0))
        col2 = pad + cw // 2 + 4
        lbl_col = (0.48, 0.58, 0.72, 1.0)
        val_col = (0.92, 0.95, 1.0, 1.0)
        match = abs(cathode - target) < 0.05
        dep_col = (0.30, 0.92, 0.60, 1.0) if match else (0.98, 0.82, 0.35, 1.0)

        self._text(pad + 10, y + 18, "CATHODE", lbl_col, max_chars=14)
        self._text(pad + 10, y + 36, f"{cathode:+.3f}", dep_col, max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(col2, y + 18, "TARGET", lbl_col, max_chars=14)
        self._text(col2, y + 36, f"{target:+.3f}", (0.98, 0.82, 0.35, 1.0), max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)

        self._text(pad + 10, y + 60, "EP TICK", lbl_col, max_chars=14)
        self._text(pad + 10, y + 77, f"{tick}", val_col, max_chars=14)
        self._text(col2, y + 60, "FPS", lbl_col, max_chars=14)
        self._text(col2, y + 77, f"{fps:.1f}", val_col, max_chars=14)

        # RMSD sparkline card
        y += card_h + 10
        spark_h = 150
        self._draw_rect(pad, y, cw, spark_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, spark_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "ERROR TRACE", lbl_col, max_chars=16)
        n_frames = len(err_vals)
        self._text(pad + cw - 92, y + 16, f"tick {cursor + 1}/{max(1, n_frames)}", (0.42, 0.52, 0.66, 1.0), max_chars=16)
        gx, gy, gw, gh = pad + 10, y + 24, cw - 20, spark_h - 32
        ymax = max(0.25, max(err_vals) if err_vals else 0.25)
        self._sparkline(gx, gy, gw, gh, err_vals, 0.0, ymax, (0.98, 0.45, 0.40, 0.95), cursor=cursor)

        # Anode drives, cathode readout, and target, tick by tick.
        y += spark_h + 10
        fld_h = 250
        self._draw_rect(pad, y, cw, fld_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, fld_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 18, "ANODES & CATHODE", lbl_col, max_chars=18)
        self._text(pad + cw - 92, y + 18, f"err {abs(cathode - target):.3f}", val_col, max_chars=12)
        q_w = (cw - 20) // 4
        self._text(pad + 10, y + 38, f"A {anode_a:+.2f}", (0.35, 0.92, 0.96, 1.0), max_chars=10)
        self._text(pad + 10 + q_w, y + 38, f"B {anode_b:+.2f}", (0.95, 0.55, 0.15, 1.0), max_chars=10)
        self._text(pad + 10 + 2 * q_w, y + 38, f"C {cathode:+.2f}", (0.98, 0.35, 0.78, 1.0), max_chars=10)
        self._text(pad + 10 + 3 * q_w, y + 38, f"T {target:+.2f}", (0.98, 0.82, 0.35, 1.0), max_chars=10)
        ax, ay, aw, ah = pad + 10, y + 48, cw - 20, fld_h - 68
        self._draw_rect(ax, ay, aw, ah, (0.045, 0.06, 0.09, 1.0))
        self._sparkline(ax, ay, aw, ah, [0.0, 0.0], -1.0, 1.0, (0.20, 0.25, 0.32, 0.9), fill_bg=False)
        self._sparkline(ax, ay, aw, ah, anode_a_vals, -1.0, 1.0, (0.35, 0.92, 0.96, 0.90), fill_bg=False, cursor=cursor)
        self._sparkline(ax, ay, aw, ah, anode_b_vals, -1.0, 1.0, (0.95, 0.55, 0.15, 0.90), fill_bg=False, cursor=cursor)
        self._sparkline(ax, ay, aw, ah, target_vals, -1.0, 1.0, (0.98, 0.82, 0.35, 0.90), fill_bg=False, cursor=cursor)
        self._sparkline(ax, ay, aw, ah, cathode_vals, -1.0, 1.0, (0.98, 0.35, 0.78, 0.98), fill_bg=False, cursor=cursor)
        self._text(pad + 10, y + fld_h - 12, "-1 .. +1 (zero line in gray)", (0.42, 0.52, 0.66, 1.0), max_chars=30)

        # Legend card with colored swatches (2 columns)
        y += fld_h + 8
        leg_h = 98
        self._draw_rect(pad, y, cw, leg_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, leg_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "LEGEND", lbl_col, max_chars=14)
        legend_items = [
            ((0.35, 0.92, 0.96, 1.0), "Anode +", True),
            ((0.95, 0.55, 0.15, 1.0), "Anode -", True),
            ((0.98, 0.35, 0.78, 1.0), "Cathode", True),
            ((0.96, 0.40, 0.36, 1.0), "Field h0 > 0", self.hidden_view_enabled),
            ((0.42, 0.52, 0.98, 1.0), "Field h0 < 0", self.hidden_view_enabled),
            ((0.22, 0.92, 0.58, 1.0), "Field h1 > 0", self.h1_view_enabled),
            ((0.95, 0.68, 0.20, 1.0), "Field h1 < 0", self.h1_view_enabled),
            ((1.0, 0.86, 0.20, 1.0), "Activity |dh|", self.disturbance_view_enabled),
            ((0.15, 0.95, 0.55, 1.0), "Gradient", self.gradient_view_enabled),
            ((0.72, 0.48, 1.00, 1.0), "Flux", self.flux_view_enabled),
        ]
        half_n = (len(legend_items) + 1) // 2
        for idx, (col, name, enabled) in enumerate(legend_items):
            col_i = idx // half_n
            row_i = idx % half_n
            rx = pad + 12 + col_i * (cw // 2)
            row_y = y + 24 + row_i * 14
            swatch = col if enabled else (0.28, 0.32, 0.38, 1.0)
            ink = (0.82, 0.87, 0.94, 1.0) if enabled else (0.36, 0.42, 0.50, 1.0)
            self._draw_rect(rx, row_y, 9, 9, swatch)
            self._text(rx + 14, row_y + 9, name, ink, max_chars=16)

        self._render_train_panel(window_width, window_height)
        if self.watching and self._watch_label:
            lx = self.left_margin + 8
            ly = self.top_margin + 4
            self._draw_rect(lx, ly, 8 * len(self._watch_label) + 16, 18, (0.05, 0.065, 0.095, 0.82))
            self._text(lx + 8, ly + 13, self._watch_label, (0.92, 0.96, 1.0, 1.0), max_chars=32)
        if _MEDIUM["excitable"]:
            tag = "MEDIUM: EXCITABLE MUX" if EXCITABLE_MUX else "MEDIUM: EXCITABLE"
            lx = self.left_margin + 8
            ly = self.top_margin + 4 + (22 if self.watching and self._watch_label else 0)
            self._draw_rect(lx, ly, 8 * len(tag) + 16, 18, (0.05, 0.065, 0.095, 0.82))
            self._text(lx + 8, ly + 13, tag, (0.98, 0.78, 0.30, 1.0), max_chars=32)
        self._render_transport(anode_a, anode_b)

        # Controls footer
        y += leg_h + 14
        if y + 56 <= window_height:
            self._text(pad + 4, y + 10, "Q  h0        W  h1", (0.48, 0.56, 0.68, 1.0), max_chars=32)
            self._text(pad + 4, y + 25, "D  Activity  G  Gradient", (0.48, 0.56, 0.68, 1.0), max_chars=32)
            self._text(pad + 4, y + 40, "F  Flux      R  Reset  ESC Quit", (0.48, 0.56, 0.68, 1.0), max_chars=32)

        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glPopAttrib()

    def render(self, terrain, topology, cargo, hidden_channels=None, source_mask=None, dest_mask=None, anode_value=None, cnn=None):
        """RGBA: field tint, anode drive on the anode cells. Rings are drawn by the viewer."""
        image = torch.zeros((4, self.world_size, self.world_size), device=device, dtype=torch.float32)
        # Dim background for live lattice
        image[0] = 0.08 * topology
        image[1] = 0.08 * topology
        image[2] = 0.10 * topology
        image[3] = 1.0

        # The cathode cell shows the field. The anode cells show the driven value.
        landmark = torch.zeros((self.world_size, self.world_size), dtype=torch.bool, device=device)

        if hidden_channels is not None and self.hidden_view_enabled and HIDDEN_CHANNELS >= 1:
            # Coral where h > 0, periwinkle where h < 0. Sqrt lifts shallow slopes off black.
            h = hidden_channels[0]
            mag = torch.sqrt(torch.clamp(h.abs(), 0.0, 1.0))
            strength = (0.88 * mag).clamp(0.0, 1.0)
            red = torch.where(h >= 0, torch.full_like(h, 0.96), torch.full_like(h, 0.42))
            green = torch.where(h >= 0, torch.full_like(h, 0.40), torch.full_like(h, 0.52))
            blue = torch.where(h >= 0, torch.full_like(h, 0.36), torch.full_like(h, 0.98))
            keep = 1.0 - strength
            open_cell = ~landmark
            for channel, src in enumerate((red, green, blue)):
                mixed = (image[channel] * keep + src * strength).clamp(0.0, 1.0)
                image[channel] = torch.where(open_cell, mixed, image[channel])

        if hidden_channels is not None and self.h1_view_enabled and hidden_channels.shape[0] >= 2:
            # Mint where h1 > 0, amber where h1 < 0. Softer blend when overlaid on h0.
            h1 = hidden_channels[1]
            mag = torch.sqrt(torch.clamp(h1.abs(), 0.0, 1.0))
            gain = 0.55 if self.hidden_view_enabled else 0.88
            strength = (gain * mag).clamp(0.0, 1.0)
            red = torch.where(h1 >= 0, torch.full_like(h1, 0.22), torch.full_like(h1, 0.95))
            green = torch.where(h1 >= 0, torch.full_like(h1, 0.92), torch.full_like(h1, 0.68))
            blue = torch.where(h1 >= 0, torch.full_like(h1, 0.58), torch.full_like(h1, 0.20))
            keep = 1.0 - strength
            open_cell = ~landmark
            for channel, src in enumerate((red, green, blue)):
                mixed = (image[channel] * keep + src * strength).clamp(0.0, 1.0)
                image[channel] = torch.where(open_cell, mixed, image[channel])

        if source_mask is not None:
            on_anode = source_mask > 0.5
            drive = anode_value if anode_value is not None else torch.zeros_like(source_mask)
            mag = drive.abs().clamp(0.0, 1.0)
            pos = drive >= 0
            red = torch.where(pos, torch.full_like(drive, 0.20), torch.full_like(drive, 0.95))
            green = torch.where(pos, torch.full_like(drive, 0.90), torch.full_like(drive, 0.55))
            blue = torch.where(pos, torch.full_like(drive, 0.96), torch.full_like(drive, 0.15))
            strength = (0.45 + 0.50 * mag).clamp(0.0, 1.0)
            keep = 1.0 - strength
            for channel, src in enumerate((red, green, blue)):
                mixed = (image[channel] * keep + src * strength).clamp(0.0, 1.0)
                image[channel] = torch.where(on_anode, mixed, image[channel])

        open_cell = torch.ones((self.world_size, self.world_size), dtype=torch.bool, device=device)
        if cargo is not None:
            open_cell = open_cell & (cargo <= 0.5)
        if source_mask is not None:
            open_cell = open_cell & (source_mask <= 0.5)

        if self.gradient_view_enabled and hidden_channels is not None and HIDDEN_CHANNELS >= 1:
            sloped = torch.zeros((self.world_size, self.world_size), dtype=torch.bool, device=device)
            for c in self._active_field_channels(int(hidden_channels.shape[0])):
                h = hidden_channels[c]
                padded = torch.nn.functional.pad(h, (1, 1, 1, 1))
                gx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
                gy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
                sloped = sloped | ((gx * gx + gy * gy) > 1e-8)
            self._tint_cells(image, open_cell & sloped, (0.15, 0.95, 0.55), 0.40)

        if self.flux_view_enabled and hidden_channels is not None and cnn is not None:
            flux = self._compute_flux(hidden_channels, cnn)
            if flux is not None:
                jx, jy = flux
                mag = torch.sqrt(jx * jx + jy * jy)
                peak = float(mag.max().item())
                if peak > 1e-6:
                    active = open_cell & (mag > 0.15 * peak)
                    self._tint_cells(image, active, (0.72, 0.48, 1.0), 0.35)

        if self.disturbance_view_enabled:
            trail = self._disturbance_map()
            if trail is not None:
                # Gold wash wherever the field moved at all. The field still shows through.
                moved = open_cell & (trail > 1e-4)
                self._tint_cells(image, moved, (1.0, 0.86, 0.20), 0.40)

        if cargo is not None:
            occupied = cargo > 0.5
            image[0] = torch.where(occupied, torch.full_like(image[0], 0.98), image[0])
            image[1] = torch.where(occupied, torch.full_like(image[1], 0.78), image[1])
            image[2] = torch.where(occupied, torch.full_like(image[2], 0.18), image[2])

        return image

    def _tint_cells(self, image, mask, rgb, alpha):
        """Blend a solid color over masked cells so the field stays visible."""
        if mask is None:
            return
        keep = 1.0 - float(alpha)
        for channel, value in enumerate(rgb):
            mixed = (image[channel] * keep + float(value) * float(alpha)).clamp(0.0, 1.0)
            image[channel] = torch.where(mask, mixed, image[channel])

    def _setup_opengl(self):
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    def update_texture(self, image_tensor):
        if not self.opengl_initialized:
            return
        from config import DEVICE_TYPE
        if image_tensor.device.type != 'cuda' and image_tensor.device.type != DEVICE_TYPE:
            image_tensor = image_tensor.to(device)
        # The viewport magnifies the lattice. Uploading a PIXEL_SCALE_FACTOR copy
        # just to stretch it was a full GPU flush of a 20× larger image.
        image_np = (image_tensor.clamp(0, 1) * PIXEL_SCALE).permute(1, 2, 0).contiguous().byte().cpu().numpy()
        height, width = int(image_np.shape[0]), int(image_np.shape[1])
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, image_np)

    def _draw_vector_arrows(self, dx_grid, dy_grid, width, height, min_mag, scale_mag, rgb):
        mag = np.sqrt(dx_grid * dx_grid + dy_grid * dy_grid)
        sel = mag >= min_mag
        if not np.any(sel):
            return
        dx = dx_grid[sel]
        dy = dy_grid[sel]
        mag = mag[sel]
        amp = np.minimum(1.0, mag / max(1e-6, scale_mag))
        ux = dx / mag
        uy = dy / mag
        cell = 2.0 / float(width)
        length = (0.42 * cell) * (0.28 + 0.72 * amp)
        ys, xs = np.nonzero(sel)
        cx = (xs + 0.5) / float(width) * 2.0 - 1.0
        cy = (ys + 0.5) / float(height) * 2.0 - 1.0
        x1 = cx + ux * length
        y1 = cy + uy * length
        head = length * 0.38
        wing = length * 0.32
        bx = x1 - ux * head
        by = y1 - uy * head
        px = uy * wing
        py = ux * wing
        verts = np.empty((dx.shape[0], 6, 2), dtype=np.float32)
        verts[:, 0, 0] = cx - ux * length * 0.25
        verts[:, 0, 1] = cy - uy * length * 0.25
        verts[:, 1, 0] = x1
        verts[:, 1, 1] = y1
        verts[:, 2, 0] = x1
        verts[:, 2, 1] = y1
        verts[:, 3, 0] = bx - px
        verts[:, 3, 1] = by + py
        verts[:, 4, 0] = x1
        verts[:, 4, 1] = y1
        verts[:, 5, 0] = bx + px
        verts[:, 5, 1] = by - py
        colors = np.empty((dx.shape[0], 6, 4), dtype=np.float32)
        colors[..., 0] = rgb[0]
        colors[..., 1] = rgb[1]
        colors[..., 2] = rgb[2]
        colors[..., 3] = (0.35 + 0.55 * amp)[:, None]
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(1.5)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(2, GL_FLOAT, 0, verts)
        glColorPointer(4, GL_FLOAT, 0, colors)
        glDrawArrays(GL_LINES, 0, int(verts.shape[0] * 6))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)
        glLineWidth(1.0)
        glColor4f(1.0, 1.0, 1.0, 1.0)

    def _render_gradient_arrows(self, simulation_data):
        """Arrows along ∇h for the active field channel(s) (Q=h0, W=h1)."""
        if not self.gradient_view_enabled or not simulation_data:
            return
        hc = simulation_data.get("hidden_channels")
        if hc is None or hc.numel() == 0:
            return
        palette = ((0.55, 1.0, 0.72), (0.95, 0.85, 0.35))
        for c in self._active_field_channels(int(hc.shape[0])):
            h = hc[c].detach()
            height, width = int(h.shape[0]), int(h.shape[1])
            if height < 2 or width < 2:
                continue
            padded = torch.nn.functional.pad(h, (1, 1, 1, 1))
            gx = ((padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5).cpu().numpy()
            gy = ((padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5).cpu().numpy()
            self._draw_vector_arrows(gx, gy, width, height, 0.008, 0.08, palette[c % len(palette)])

    def _render_flux_arrows(self, simulation_data):
        """Arrows along the learned kernel's signal flux (Jx, Jy)."""
        if not self.flux_view_enabled or not simulation_data:
            return
        flux = self._compute_flux(simulation_data.get("hidden_channels"), simulation_data.get("cnn"))
        if flux is None:
            return
        jx, jy = flux
        height, width = int(jx.shape[0]), int(jx.shape[1])
        if height < 2 or width < 2:
            return
        jx_np = jx.cpu().numpy()
        jy_np = jy.cpu().numpy()
        peak = float(np.sqrt(jx_np * jx_np + jy_np * jy_np).max())
        if peak < 1e-6:
            return
        self._draw_vector_arrows(jx_np, jy_np, width, height, 0.08 * peak, 0.75 * peak, (0.78, 0.56, 1.0))

    def _cell_outline(self, cx, cy, half, rgb):
        glColor4f(rgb[0], rgb[1], rgb[2], 1.0)
        glLineWidth(2.0)
        glBegin(GL_LINE_LOOP)
        glVertex2f(cx - half, cy - half)
        glVertex2f(cx + half, cy - half)
        glVertex2f(cx + half, cy + half)
        glVertex2f(cx - half, cy + half)
        glEnd()

    def _marker_cells(self, mask):
        if mask is None or mask.numel() == 0 or not bool((mask > 0.5).any().item()):
            return []
        ys, xs = torch.where(mask > 0.5)
        return list(zip(xs.detach().cpu().tolist(), ys.detach().cpu().tolist()))

    def _render_markers(self, simulation_data):
        """Square outline around each anode (cyan) and the cathode (magenta)."""
        if not simulation_data:
            return
        source = simulation_data.get("source_mask")
        dest = simulation_data.get("dest_mask")
        sample = source if source is not None else dest
        if sample is None:
            return
        height, width = int(sample.shape[0]), int(sample.shape[1])
        half = 0.46 * (2.0 / float(width))
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        for x, y in self._marker_cells(source):
            cx = (x + 0.5) / width * 2.0 - 1.0
            cy = (y + 0.5) / height * 2.0 - 1.0
            self._cell_outline(cx, cy, half, (0.35, 0.92, 0.96))
        for x, y in self._marker_cells(dest):
            cx = (x + 0.5) / width * 2.0 - 1.0
            cy = (y + 0.5) / height * 2.0 - 1.0
            self._cell_outline(cx, cy, half, (0.98, 0.35, 0.78))
        glLineWidth(1.0)
        glColor4f(1.0, 1.0, 1.0, 1.0)

    def render_opengl(self, simulation_data=None, env_coupling_on=True, replay_mode=False, current_best_cnn=None, logger=None):
        if not self.opengl_initialized:
            return
        glClear(GL_COLOR_BUFFER_BIT)
        window_height = self.render_size + self.top_margin + self.bottom_margin
        viewport_y = window_height - self.top_margin - self.render_size
        glViewport(self.left_margin, viewport_y, self.render_size, self.render_size)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(-1.0, -1.0)
        glTexCoord2f(1.0, 0.0); glVertex2f(1.0, -1.0)
        glTexCoord2f(1.0, 1.0); glVertex2f(1.0, 1.0)
        glTexCoord2f(0.0, 1.0); glVertex2f(-1.0, 1.0)
        glEnd()
        self._render_gradient_arrows(simulation_data)
        self._render_flux_arrows(simulation_data)
        self._render_markers(simulation_data)
        self._draw_hud(simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger)
        glutSwapBuffers()

    def _draw_hud(self, simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger):
        """Redraw the side panels about ten times a second.

        The panels are immediate-mode text. Rebuilding them on every tick was most of
        the frame. The lattice itself still updates every tick.
        """
        now = time.time()
        stale = now - getattr(self, "_hud_t", 0.0) >= 0.1
        hud = getattr(self, "_hud_list", None)
        if hud is None or stale:
            if hud:
                glDeleteLists(hud, 1)
            hud = glGenLists(1)
            glNewList(hud, GL_COMPILE)
            self.render_debug_info(simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger)
            glEndList()
            self._hud_list = hud
            self._hud_t = now
        glCallList(hud)


def clear_saved_networks():
    files = (
        glob.glob('data/cnn_*.pt')
        + glob.glob('data/cnn_rl_*.pt')
        + glob.glob('data/cnn_es_*.pkl')
    )
    # Only clear top-level checkpoints, not archived run_* folders
    files = sorted(set(files))
    for file in files:
        try:
            os.remove(file)
            print(f"Removed: {file}")
        except Exception as e:
            print(f"Error removing {file}: {e}")
    if files:
        print(f"Cleared {len(files)} saved network files")


def _library_path():
    return os.path.join("data", "library", "index.json")


_SESSION_FROM_FILE = re.compile(r"cnn_(?:es_|rl_)?([A-Za-z0-9]+)_", re.IGNORECASE)
_SESSION_FROM_NAME = re.compile(r"^([A-Za-z0-9]+)_gen\d+", re.IGNORECASE)


def infer_library_session(path, name):
    """Training-run id from a checkpoint filename, else from a saved model name."""
    base = os.path.basename(path or "")
    if not base.startswith("cnn_"):
        base = ""
    match = _SESSION_FROM_FILE.search(base)
    if match:
        return match.group(1)
    match = _SESSION_FROM_NAME.match(str(name or ""))
    if match:
        return match.group(1)
    return "other"


def load_library():
    path = _library_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, list):
        return []
    changed = False
    for entry in data:
        if isinstance(entry, dict) and not entry.get("session"):
            entry["session"] = infer_library_session(None, entry.get("name"))
            changed = True
    if changed:
        write_library(data)
    return data


def write_library(entries):
    os.makedirs(os.path.dirname(_library_path()), exist_ok=True)
    with open(_library_path(), "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def _unique_library_name(entries, name):
    taken = {str(e.get("name", "")) for e in entries}
    base = (name or "model").strip() or "model"
    if base not in taken:
        return base
    n = 2
    while f"{base} {n}" in taken:
        n += 1
    return f"{base} {n}"


def resolve_library_session(source_path, name, fallback=None):
    base = os.path.basename(source_path or "")
    if base.startswith("cnn_"):
        found = infer_library_session(source_path, None)
        if found != "other":
            return found
    if source_path:
        ab = os.path.abspath(source_path)
        for entry in load_library():
            stored = entry.get("file")
            if stored and os.path.abspath(stored) == ab and entry.get("session"):
                return entry["session"]
    if fallback:
        return fallback
    return infer_library_session(None, name)


def save_model_to_library(cnn, source_path, name, session=None):
    """Copy the viewer model into data/library and record it in the index."""
    os.makedirs(os.path.join("data", "library"), exist_ok=True)
    entry_id = uuid.uuid4().hex[:8]
    dest = os.path.abspath(os.path.join("data", "library", f"{entry_id}.pt"))
    gene = "—"
    src = source_path if source_path and os.path.isfile(source_path) else None
    if src and src.endswith(".pt"):
        shutil.copy2(src, dest)
        side = src[:-3] + ".genome.pkl"
        if os.path.isfile(side):
            shutil.copy2(side, dest[:-3] + ".genome.pkl")
        from es_hyperneat import gene_code_of_file
        gene = gene_code_of_file(dest)
    elif src and src.endswith(".pkl"):
        shutil.copy2(src, dest[:-3] + ".pkl")
        dest = dest[:-3] + ".pkl"
        from es_hyperneat import gene_code_of_file
        gene = gene_code_of_file(dest)
    else:
        blob = {
            k: v.detach().cpu()
            for k, v in cnn.state_dict().items()
            if torch.is_tensor(v)
        }
        torch.save(blob, dest)
    entries = load_library()
    entry = {
        "id": entry_id,
        "name": _unique_library_name(entries, name),
        "file": dest,
        "gene": gene,
        "session": resolve_library_session(source_path, name, session),
    }
    entries.insert(0, entry)
    write_library(entries)
    return entry


def rename_library_entry(entry_id, name):
    entries = load_library()
    clean = (name or "").strip() or "model"
    for entry in entries:
        if entry.get("id") == entry_id:
            entry["name"] = clean
            break
    write_library(entries)
    return clean


def _load_matching_state(cnn, state):
    """Load tensors that exist and match shape. Skip the rest so old checkpoints open."""
    own = cnn.state_dict()
    incoming = state.get("conv1.weight")
    if (
        torch.is_tensor(incoming)
        and "conv1.weight" in own
        and tuple(incoming.shape) != tuple(own["conv1.weight"].shape)
    ):
        print("Checkpoint input width doesn't match this network; leaving it randomly initialized")
        cnn._weights_loaded = False
        return 1
    matched = {}
    skipped = 0
    for key, value in state.items():
        if not torch.is_tensor(value) or key not in own:
            continue
        if tuple(value.shape) != tuple(own[key].shape):
            skipped += 1
            continue
        matched[key] = value
    if matched:
        cnn.load_state_dict(matched, strict=False)
        cnn._weights_loaded = True
    if skipped:
        print(f"Skipped {skipped} checkpoint tensors with a different shape")
    return skipped


def load_cnn_checkpoint(path):
    """Load ES-HyperNEAT genome, RL/HyperNEAT state_dict, or GA CPPN genome."""
    if str(path).endswith(".pkl"):
        from es_hyperneat import load_es_policy
        return load_es_policy(path, device)
    cnn = CargoCNN(device)
    # HyperNEAT .pt may embed a NEAT genome → must allow full unpickle.
    try:
        state_dict = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        state_dict = torch.load(path, map_location=device)
    if isinstance(state_dict, dict) and state_dict.get("_excitable_mux"):
        return excitable_mux.model_from_blob(state_dict)
    if isinstance(state_dict, dict) and state_dict.get("_excitable"):
        return excitable_train.model_from_blob(state_dict)
    if isinstance(state_dict, dict) and state_dict.get("_es_hyperneat"):
        from es_hyperneat import CargoESPolicy
        policy = CargoESPolicy(device)
        policy.load_state_dict(state_dict)
        return policy
    has_conv = any(
        isinstance(k, str) and (k.startswith("conv1.weight") or k.startswith("conv2.weight"))
        for k in state_dict
    )
    if has_conv:
        # Drop non-tensor extras and any tensor whose shape no longer matches
        # (cargo/dest checkpoints have a different input width).
        tensor_state = {
            k: v for k, v in state_dict.items()
            if torch.is_tensor(v) and (k.startswith("conv1.") or k.startswith("conv2.") or k.startswith("cppn."))
        }
        _load_matching_state(cnn, tensor_state)
        return cnn
    # Genome-only / CPPN state
    tensor_state = {k: v for k, v in state_dict.items() if torch.is_tensor(v)}
    _load_matching_state(cnn, tensor_state if tensor_state else {})
    if not tensor_state:
        cnn.load_genome(state_dict)
    return cnn


def load_latest_cnn():
    """Prefer most pad-capable RL ckpt, else highest-return best/greedy, else newest ep/gen."""
    import re as _re
    pad_ranked = []
    for path in glob.glob('data/cnn_rl_*_pads*_*.pt'):
        m = _re.search(r'_pads(\d+)_([-\d.]+)\.pt$', path)
        if m:
            # Prefer more pads, then higher return
            pad_ranked.append((int(m.group(1)), float(m.group(2)), path))
    if pad_ranked:
        latest_file = max(pad_ranked, key=lambda x: (x[0], x[1]))[2]
    else:
        ranked = []
        for path in glob.glob('data/cnn_rl_*_best_*.pt') + glob.glob('data/cnn_rl_*_greedy*.pt'):
            m = _re.search(r'_([-\d.]+)\.pt$', path)
            if m:
                ranked.append((float(m.group(1)), path))
        if ranked:
            latest_file = max(ranked, key=lambda x: x[0])[1]
        else:
            files = (
                glob.glob('data/cnn_es_*_gen*_*.pkl')
                + glob.glob('data/cnn_*_gen*_*.pt')
                + glob.glob('data/cnn_rl_*_ep*_*.pt')
            )
            if not files:
                print("No saved models found in data/ directory")
                return None
            files.sort(key=os.path.getmtime, reverse=True)
            latest_file = files[0]
    try:
        cnn = load_cnn_checkpoint(latest_file)
        print(f"Loaded model: {latest_file}")
        return cnn
    except Exception as e:
        print(f"Couldn't load {latest_file}: {e}")
        return None


def _pid_alive(pid):
    """True when a POSIX process with this pid still exists."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def write_job_status(update, path=None):
    """Merge a training-job snapshot for the viewer. No-op outside a TRAIN job."""
    explicit_path = path is not None
    path = path or os.environ.get("CARGO_JOB_STATUS")
    if not path:
        return
    update = dict(update)
    data = {}
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, json.JSONDecodeError):
            data = {}
    row = update.pop("hist_row", None)
    if row is not None:
        hist = [h for h in data.get("hist") or [] if h[0] != row[0]]
        hist.append(row)
        hist.sort(key=lambda h: h[0])
        data["hist"] = hist
    if not explicit_path and "pid" not in update and update.get("status") not in ("done", "stopped"):
        data["pid"] = os.getpid()
    data.update(update)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def start_cnn_evolution(grapher: Grapher | None = None, load_latest=False, seed_path=None):
    print("Starting CNN Evolution Training (cargo lattice)...")
    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method('spawn', force=True)
    engine = str(TRAIN_ENGINE).lower()
    chosen = _current_train_map()
    if chosen:
        apart = int(round(2 * float(chosen["radius"])))
        if len(chosen["pads"]) >= 4:
            layout = f"{len(chosen['pads'])} dests at 90 degrees"
        else:
            layout = f"dests {apart} apart"
        print(f"Map: {chosen['name']}  radius={chosen['radius']:.0f}  {layout}")
    print(f"Train engine={engine} world={TRAIN_WORLD_SIZE} max_time={CNN_TRAINING_MAX_TIME} "
          f"layouts={CNN_FITNESS_LAYOUTS}")
    print(f"Source=center {CARGO_SOURCE}  orbit_radius={DEST_ORBIT_RADIUS} "
          f"steps/rev={DEST_ORBIT_PERIOD} (scaled on train world)")
    pads = _fitness_pad_indices()
    pad_agg = str(CNN_FITNESS_PAD_AGG).lower()
    advance = "dest +90° on delivery" if DEST_ADVANCE_ON_DEPOSIT else "no dest rotate (deposit ends episode)"
    if pad_agg == "episode":
        score_desc = (
            f"per dest: delivered*({CNN_FITNESS_DELIVER_BASE:g}+{CNN_FITNESS_SPEED_BONUS:g}*(1−t/T)) − "
            f"{CNN_FITNESS_RMSD_EPS:g}*meanRMSD; "
            f"episode = min + {CNN_FITNESS_EPISODE_MEAN_WEIGHT:g}*mean"
        )
    else:
        score_desc = (
            f"{CNN_FITNESS_DEPOSIT_COEF:g}*deps − {CNN_FITNESS_RMSD_EPS:g}*meanRMSD "
            f"(softmin gate={CNN_FITNESS_SOFTMIN_GATE:g})"
        )
    print(
        f"Episode: {advance}; "
        f"fitness = {pad_agg} over dest starts {list(pads)} (east/west): {score_desc}; "
        f"fresh world+hidden each dest start"
    )
    if engine == "es_hyperneat":
        from es_hyperneat import ES_VERSION, es_params
        if ES_EVOLVABLE_SUBSTRATE:
            print(
                f"CPPN genome: PUREPLES ES-HyperNEAT · NEAT pop={ES_POPULATION_SIZE} "
                f"· substrate={ES_VERSION} · {es_params(ES_VERSION)}"
            )
        else:
            print(
                f"CPPN genome: HyperNEAT (no ES) · NEAT pop={ES_POPULATION_SIZE} "
                f"· CPPN→CNN kernels · GPU eval"
            )
        evolution_driver = ESHyperNEATEvolutionDriver(
            TRAIN_WORLD_SIZE, epochs=CNN_TRAINING_EPOCHS, max_time=CNN_TRAINING_MAX_TIME
        )
        if seed_path:
            if not (os.path.isfile(seed_path) and evolution_driver.pop.load_genome_file(seed_path)):
                print(f"Cannot start a training job from {seed_path}")
                write_job_status({"status": "done", "notes": "could not load seed"})
                return None
            print(f"New training job {evolution_driver.pop.run_id} from {seed_path}")
            write_job_status({
                "run": evolution_driver.pop.run_id,
                "status": "running",
                "gen": 0,
                "total": int(CNN_TRAINING_EPOCHS),
                "notes": f"seed {os.path.basename(seed_path)}",
            })
        elif load_latest:
            files = (
                glob.glob("data/cnn_es_*_gen*_*.pkl")
                + glob.glob("data/cnn_es_*_gen*_*.pt")
            )
            if files:
                files.sort(key=os.path.getmtime, reverse=True)
                latest = files[0]
                if evolution_driver.pop.load_genome_file(latest):
                    print(f"Warm-started HyperNEAT from {latest}")
                else:
                    print(f"Skipping incompatible warm-start {latest}")
    else:
        n_genome = sum(p.numel() for p in BasicCPPN(device, n_outputs=CargoCNN.CPPN_HEADS).parameters())
        if CPPN_DISCRETE:
            alphabet = list(CPPN_DISC_VALUES)
            print(f"CPPN genome: discrete ternary {alphabet} · {n_genome} params · "
                  f"|S|={len(alphabet)}^{n_genome}")
        else:
            print(f"CPPN genome: continuous GA · {n_genome} params · mut±{CNN_MUTATION_MAGNITUDE}")
        evolution_driver = CNNEvolutionDriver(
            TRAIN_WORLD_SIZE, epochs=CNN_TRAINING_EPOCHS, max_time=CNN_TRAINING_MAX_TIME
        )
        if load_latest:
            if evolution_driver.ga.load_latest_model():
                parent = evolution_driver.ga.subjects[0]
                for i in range(1, CNN_POPULATION_SIZE):
                    for name in ('fc1', 'fc2', 'fc3'):
                        getattr(evolution_driver.ga.subjects[i].cppn, name).weight.data = getattr(parent.cppn, name).weight.data.clone()
                        getattr(evolution_driver.ga.subjects[i].cppn, name).bias.data = getattr(parent.cppn, name).bias.data.clone()
                    evolution_driver.ga.subjects[i].regenerate_from_cppn()
                evolution_driver.ga.fittest_index = 0
                evolution_driver.ga.mutate()
                print("Loaded latest model, seeded population, mutated children for gen-1 diversity")
    evolution_driver.grapher = grapher
    best_cnn = evolution_driver.run_evolution()
    print(f"\nTraining completed!")
    if engine == "es_hyperneat" and ES_EVOLVABLE_SUBSTRATE:
        print(f"Best ES-HyperNEAT policy genome_key={getattr(best_cnn, 'genome_key', None)}")
    else:
        print(f"Best CNN parameters:")
        print(f"conv1 weight shape: {best_cnn.conv1.weight.data.shape}")
        print(f"conv2 weight shape: {best_cnn.conv2.weight.data.shape}")
    return best_cnn


def _rl_temperature_for_episode(ep: int, anneal_start_ep: int = 1) -> float:
    """Linear anneal after anneal_start_ep (held high until first greedy pad)."""
    t0 = float(RL_TEMPERATURE)
    t1 = float(RL_TEMPERATURE_END)
    n = max(1, int(RL_TEMPERATURE_ANNEAL_EPISODES))
    step = max(0, ep - int(anneal_start_ep))
    frac = min(1.0, step / max(1, n - 1))
    return t0 + (t1 - t0) * frac


def _local_dest_dir(cy: int, cx: int, dest_xy, require_visible: bool = True) -> int | None:
    """
    Ring index for one Moore step toward dest (non-wrap).
    Training-only target — not a net input.
    When require_visible=True (default), only fires if dest is in the 3×3 RF —
    otherwise identical observations would be asked for different labels.
    """
    dy = int(dest_xy[1]) - int(cy)
    dx = int(dest_xy[0]) - int(cx)
    if dy == 0 and dx == 0:
        return None
    if require_visible and (abs(dy) > 1 or abs(dx) > 1):
        return None
    step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
    step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
    for i, (rdy, rdx) in enumerate(CargoCNN._RING_DYDX):
        if (rdy, rdx) == (step_y, step_x):
            return i
    return None


def _place_split_dests(om, near, far):
    """East dest at `near`, west dest at `far`. Both marks stay on.

    The nearer dest is strictly closer, so a fixed hill from the source feeds only that one.
    Arrival does not clear the field and does not change either mark.
    """
    H = om.world_size
    sx, sy = int(om.source_xy[0]), int(om.source_xy[1])

    def clamp_x(x, away):
        x = int(max(0, min(H - 1, round(x))))
        if x == sx:
            x = min(H - 1, sx + 1) if away > 0 else max(0, sx - 1)
        return x

    nx = clamp_x(sx + abs(float(near)), 1)
    fx = clamp_x(sx - abs(float(far)), -1)
    if fx == nx:
        fx = max(0, sx - 1) if nx > sx else min(H - 1, sx + 1)
    om.dest_mask.zero_()
    om.dest_mask[sy, nx] = 1.0
    om.dest_mask[sy, fx] = 1.0
    om.dest_xy = (nx, sy)
    om.dest_pinned = True
    om.reset_on_arrival = False
    om.split_counts = True
    om.dest_counts.zero_()


def _split_balance(om):
    """Score is the destination that received fewer pieces."""
    ys, xs = torch.where(om.dest_mask > 0.5)
    if ys.numel() == 0:
        return 0.0
    return float(om.dest_counts[ys, xs].min().item())


def _split_count_label(om):
    """Nearer dest's count, then the farther, for the viewer."""
    ys, xs = torch.where(om.dest_mask > 0.5)
    if ys.numel() < 2:
        return None
    sx, sy = int(om.source_xy[0]), int(om.source_xy[1])
    rows = []
    for i in range(int(ys.numel())):
        y, x = int(ys[i].item()), int(xs[i].item())
        dist = abs(x - sx) + abs(y - sy)
        rows.append((dist, int(om.dest_counts[y, x].item())))
    rows.sort()
    return "/".join(str(count) for _dist, count in rows)


def _run_split_episode(cnn, world_size, map_spec, collect_tick_data):
    """One source, both dests on, field kept. Fitness is the smaller dest count."""
    sim = Simulation(enable_debug=False, world_size=world_size)
    om = sim.organism_manager
    if hasattr(cnn, "reset"):
        cnn.reset()
    om.cargo_cnn = cnn
    om.freeze_orbit = True
    _place_split_dests(om, map_spec["near"], map_spec["far"])
    om.begin_episode()
    om.reset_on_arrival = False
    om.dest_pinned = True
    budget = int(map_spec.get("ticks") or 0) or 48
    rmsd_sum = 0.0
    tick_data = []
    for t in range(budget):
        data = sim.update_simulation()
        rmsd = float(data["rmsd"])
        rmsd_sum += rmsd
        if collect_tick_data and t % 10 == 0:
            n_cargo = float(om.cargo.sum().item())
            tick_data.append((t, rmsd, n_cargo, float(om.deposits), 0.0, n_cargo))
    score = _split_balance(om)
    mean_rmsd = rmsd_sum / max(1, budget)
    total = int(om.deposits)
    del sim
    return score, total, mean_rmsd, tick_data


def _eval_banner(world_size, max_time):
    return (
        f"Eval: world={world_size} pairs={len(ADDER_PAIRS)} "
        f"ticks≤{_adder_ticks(world_size)} score=1-|cathode-(a-b)/2| "
        f"layouts={CNN_FITNESS_LAYOUTS} fixed_seed={CNN_FITNESS_LAYOUT_SEED}"
    )


def _calm_field_init(cnn, scale=0.10):
    """Field training ignores the CPPN and starts from a zero-bias random residual convolution."""
    cnn.init_conv_without_cppn(scale)


def train_field_difference(seed_path=None, steps=None, world_size=None, lr=3e-3, save_dir="data", curriculum=False, sens_only_steps=None):
    """Fit the conv rule by backprop through the rollout.

    Loss is the squared cathode error at the last tick only, so a weight is
    credited for moving the signal on the way there. The target is (a−b)/2.
    """
    steps = int(CNN_TRAINING_EPOCHS if steps is None else steps)
    sens_only = int(SENS_ONLY_STEPS if sens_only_steps is None else sens_only_steps)
    world_size = int(TRAIN_WORLD_SIZE if world_size is None else world_size)
    ticks = _adder_ticks(world_size)
    baseline = _diffusion_baseline_score()
    silent = _silent_baseline_score()
    run_id = uuid.uuid4().hex[:4]
    print(
        f"Field training {run_id}: world={world_size} ticks={ticks} steps={steps} "
        f"target=(a-b)/2  loss=PID({PID_KP:g},{PID_KI:g},{PID_KD:g}) over ticks + {TRAIN_SENS_WEIGHT:g} x sensitivity, "
        f"{TRAIN_SENS_BASES} random base pairs x 3 per step"
    )
    print(
        f"Held-out test: {HELDOUT_PAIR_COUNT} fixed random pairs (seed {HELDOUT_PAIR_SEED}). "
        f"Average scores {baseline:.3f}. A silent field scores {silent:.3f} on the test set."
    )
    cnn = CargoCNN(device)
    if seed_path and os.path.isfile(seed_path):
        loaded = load_cnn_checkpoint(seed_path)
        if getattr(loaded, "_weights_loaded", False):
            cnn = loaded
            print(f"Warm-started conv weights from {seed_path}")
        else:
            print(f"Seed {seed_path} does not match; starting from a random field network")
            _calm_field_init(cnn)
    else:
        _calm_field_init(cnn)
    cnn.train()
    params = list(cnn.conv1.parameters()) + list(cnn.conv2.parameters())
    opt = torch.optim.Adam(params, lr=float(lr))
    om = CargoManager(world_size)
    om.place_adder_ports()
    train_rng = random.Random()
    test_pairs = _heldout_pairs()
    # Pool of persistent (a, b, field, age_ticks) states for long-horizon stability.
    state_pool = []
    best_score = -1.0
    best_path = None
    full_gap = int(om.adder_gap)
    full_start, full_end = _adder_window(world_size, full_gap)
    # Curriculum: the cathode starts next to the anodes, where the signal has
    # only a few cells to cross, and moves out once the stage is solved.
    stages = list(range(1, full_gap + 1)) if curriculum else [full_gap]
    stage_i = 0
    stage_steps = 0
    print(
        f"Curriculum gaps {stages} (full gap {full_gap}, window ticks {full_start}..{full_end}); "
        f"a stage advances at score ≥ {CURRICULUM_ADVANCE:.2f}"
    )
    write_job_status({
        "run": run_id,
        "status": "running",
        "gen": 0,
        "total": steps,
        "notes": f"target (a-b)/2, ticks {full_start}..{full_end}",
    })
    try:
        for step in range(1, steps + 1):
            gap = stages[stage_i]
            om.place_adder_ports(gap)
            stage_start, stage_end = _adder_window(world_size, gap)
            opt.zero_grad(set_to_none=True)
            losses = []
            abs_err = []
            sens_a_terms = []
            sens_b_terms = []
            d_a, d_b = [], []
            # Each base pair is rolled out with a and with b nudged. All three are
            # ordinary training pairs, and the differences between them are the
            # sensitivity the cathode must show: d/da = +0.5, d/db = -0.5.
            # After warmup, slot 1 resumes a pooled state to train long-horizon holding
            # and live anode transitions; fresh slots keep populating the pool.
            r = float(DRIVE_RANGE)
            for b_idx in range(int(TRAIN_SENS_BASES)):
                use_pool = (b_idx == 1 and step > sens_only and len(state_pool) > 0)
                if use_pool:
                    p_idx = train_rng.randrange(len(state_pool))
                    a, b, init_field, age = state_pool[p_idx]
                    da = SENS_DELTA if a <= r - SENS_DELTA else -SENS_DELTA
                    db = SENS_DELTA if b <= r - SENS_DELTA else -SENS_DELTA
                    n_t = int(POOL_ROLLOUT_TICKS)
                    f0, next_field = _cathode_window(
                        cnn, om, a, b, 1, n_t, init_field=init_field, return_field=True
                    )
                    nudge_start = int(gap + 2)
                    nudge_end = nudge_start + n_t - 1
                    fa = _cathode_window(cnn, om, a + da, b, nudge_start, nudge_end, init_field=init_field)
                    fb = _cathode_window(cnn, om, a, b + db, nudge_start, nudge_end, init_field=init_field)
                    new_age = age + n_t
                    if new_age >= int(POOL_MAX_AGE) or not torch.isfinite(next_field).all():
                        state_pool.pop(p_idx)
                    else:
                        state_pool[p_idx] = (a, b, next_field, new_age)
                else:
                    a = train_rng.uniform(-r, r)
                    b = train_rng.uniform(-r, r)
                    da = SENS_DELTA if a <= r - SENS_DELTA else -SENS_DELTA
                    db = SENS_DELTA if b <= r - SENS_DELTA else -SENS_DELTA
                    f0, next_field = _cathode_window(
                        cnn, om, a, b, stage_start, stage_end, return_field=True
                    )
                    fa = _cathode_window(cnn, om, a + da, b, stage_start, stage_end)
                    fb = _cathode_window(cnn, om, a, b + db, stage_start, stage_end)
                    if step > sens_only and torch.isfinite(next_field).all():
                        entry = (a, b, next_field, int(stage_end))
                        if len(state_pool) < int(STATE_POOL_SIZE):
                            state_pool.append(entry)
                        else:
                            state_pool[train_rng.randrange(len(state_pool))] = entry
                for (pa, pb), preds in (((a, b), f0), ((a + da, b), fa), ((a, b + db), fb)):
                    target = preds.new_tensor(_adder_target(pa, pb))
                    losses.append(_pid_cathode_loss(preds, target))
                    abs_err.append((preds - target).abs().mean())
                sens_a_terms.append((((fa - f0) - 0.5 * da) ** 2).mean())
                sens_b_terms.append((((fb - f0) + 0.5 * db) ** 2).mean())
                d_a.append(float(((fa - f0) / da).mean().detach()))
                d_b.append(float(((fb - f0) / db).mean().detach()))
            pid_loss = torch.stack(losses).mean()
            loss_a = torch.stack(sens_a_terms).mean()
            loss_b = torch.stack(sens_b_terms).mean()
            err = torch.stack(abs_err).mean()
            # Balance gradients across Anode A, Anode B, and PID so a solved anode's
            # large gradient can never drown out a lagging anode's tiny gradient.
            objectives = [
                (loss_a, float(TRAIN_SENS_WEIGHT)),
                (loss_b, float(TRAIN_SENS_WEIGHT)),
            ]
            if step > sens_only:
                objectives.append((pid_loss, 1.0))
            combined = [torch.zeros_like(p) for p in params]
            for idx_obj, (obj, weight) in enumerate(objectives):
                rms = float(obj.detach().clamp(min=0.0).sqrt().item())
                if rms < 1e-6:
                    continue
                grads = torch.autograd.grad(
                    obj, params, retain_graph=(idx_obj < len(objectives) - 1), allow_unused=True
                )
                norm_sq = sum(
                    float((g.detach() ** 2).sum().item()) for g in grads if g is not None
                )
                norm = norm_sq ** 0.5
                if norm > 1e-12:
                    scale = (weight * rms) / norm
                    for acc, g in zip(combined, grads):
                        if g is not None:
                            acc.add_(g.detach(), alpha=scale)
            for p, g in zip(params, combined):
                p.grad = g
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            stage_score = 1.0 - float(err.detach())
            stage_steps += 1
            sens_a = sum(d_a) / len(d_a)
            sens_b = sum(d_b) / len(d_b)

            # The task is the full gap. Score and save on the held-out random set.
            om.place_adder_ports(full_gap)
            with torch.no_grad():
                full_errs, full_sq = [], []
                for a, b in test_pairs:
                    preds = _cathode_window(cnn, om, a, b, full_start, full_end)
                    t = _adder_target(a, b)
                    full_errs.append(float((preds - t).abs().mean().item()))
                    full_sq.append(float(((preds - t) ** 2).mean().item()))
            score = 1.0 - sum(full_errs) / len(full_errs)
            mse = sum(full_sq) / len(full_sq)
            full_err = sum(full_errs) / len(full_errs)

            max_age = max((entry[3] for entry in state_pool), default=0)
            print(
                f"Step {step}/{steps}  gap={gap} stage={stage_score:.4f}  "
                f"full score={score:.4f}  mse={mse:.4f}  silent={silent:.3f}  "
                f"dC/dA={sens_a:+.3f}(+0.5)  dC/dB={sens_b:+.3f}(-0.5)  "
                f"pool={len(state_pool)} maxT={max_age}"
            )
            write_job_status({
                "run": run_id,
                "status": "running",
                "gen": step,
                "total": steps,
                "best": score,
                "deps": mse,
                "rmsd": full_err,
                "pmin": score,
                "pmax": score,
                "hist_row": [step, score, mse, full_err, score, score],
                "notes": f"field {run_id} gap {gap}",
            })

            stage_ready = (
                stage_score >= CURRICULUM_ADVANCE
                or (stage_score >= 0.85 and sens_a > 0.3 and sens_b < -0.3)
            )
            if stage_i < len(stages) - 1 and (
                stage_ready or stage_steps >= CURRICULUM_STAGE_STEPS
            ):
                stage_i += 1
                stage_steps = 0
                print(f"Advancing to gap {stages[stage_i]}")
            # Save every generation so the viewer can scrub the whole run.
            # Files are about 5 KB each. "best" is only the one we report.
            os.makedirs(save_dir, exist_ok=True)
            path = os.path.join(save_dir, f"cnn_field_{run_id}_gen{step}_{score:.6f}.pt")
            blob = {
                k: v.detach().cpu()
                for k, v in cnn.state_dict().items()
                if not k.startswith("cppn.")
            }
            from es_hyperneat import weight_code
            blob["gene_code"] = weight_code(blob)
            torch.save(blob, path)
            if score > best_score:
                best_score = score
                best_path = path
    finally:
        write_job_status({"status": "done", "best": best_score, "notes": f"field {run_id}"})
    print(f"Best score {best_score:.4f}  silent {silent:.3f}  average {baseline:.3f}  saved {best_path}")
    return cnn


def _excitable_layout(world_size, gap=None):
    """Port layout of the adder map as the excitable trainer wants it: points are (y, x)."""
    om = CargoManager(world_size)
    om.place_adder_ports(gap)
    return {
        "size": int(world_size),
        "anodes": [(int(y), int(x)) for (x, y) in om.anode_xy],
        "cathode": (int(om.cathode_xy[1]), int(om.cathode_xy[0])),
        "radius": int(EXCITABLE_STIM_RADIUS),
        "gap": int(om.adder_gap),
    }


def train_excitable_mux_job(seed_path=None, steps=None, world_size=None, save_dir="data"):
    """Train the gradient-steered excitable multiplexer on the viewer's own map."""
    steps = int(CNN_TRAINING_EPOCHS if steps is None else steps)
    world_size = int(TRAIN_WORLD_SIZE if world_size is None else world_size)
    layout = excitable_mux.mux_layout(world_size)
    seed_model = None
    if seed_path and os.path.isfile(seed_path):
        loaded = load_cnn_checkpoint(seed_path)
        if isinstance(loaded, excitable_mux.ExcitableMux):
            seed_model = loaded
            print(f"Warm-starting mux from {seed_path}")
        else:
            print(f"Seed {seed_path} is not an excitable mux checkpoint; starting fresh")
    return excitable_mux.train_mux_job(
        layout=layout,
        steps=steps,
        batch=int(EXCITABLE_MUX_BATCH),
        lr=float(EXCITABLE_MUX_LR),
        horizon=int(EXCITABLE_MUX_HORIZON),
        seed_model=seed_model,
        status_writer=write_job_status,
        save_dir=save_dir,
    )


def train_excitable_job(seed_path=None, steps=None, world_size=None, save_dir="data"):
    """Train the excitable medium's input gains and readout on the viewer's own map.

    The medium is fixed. The task is max(a, b), scored as information the cathode
    carries about it. Other anode gaps are scored but never trained on.
    """
    steps = int(CNN_TRAINING_EPOCHS if steps is None else steps)
    world_size = int(TRAIN_WORLD_SIZE if world_size is None else world_size)
    layout = _excitable_layout(world_size)
    transfer = [
        _excitable_layout(world_size, g) for g in EXCITABLE_TRANSFER_GAPS if int(g) != layout["gap"]
    ]
    seed_model = None
    if seed_path and os.path.isfile(seed_path):
        loaded = load_cnn_checkpoint(seed_path)
        if isinstance(loaded, excitable_train.ExcitableReadout):
            seed_model = loaded
            print(f"Warm-starting from {seed_path}")
        else:
            print(f"Seed {seed_path} is not an excitable checkpoint; starting from a fresh readout")
    return excitable_train.train_job(
        layout,
        steps=steps,
        batch=int(EXCITABLE_TRAIN_BATCH),
        lr=float(EXCITABLE_TRAIN_LR),
        horizon=int(EXCITABLE_TRAIN_HORIZON),
        init_gain=float(EXCITABLE_INPUT_GAIN),
        init_offset=0.0,
        heldout_n=int(EXCITABLE_HELDOUT_N),
        transfer_layouts=transfer,
        seed_model=seed_model,
        status_writer=write_job_status,
        save_dir=save_dir,
    )


def _spawn_field_train(renderer, seed_path=None):
    """Start the difference trainer as a detached process and point the viewer at its job file."""
    os.makedirs(os.path.join("data", "jobs"), exist_ok=True)
    job_id = uuid.uuid4().hex[:8]
    status_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.json"))
    log_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.log"))
    fresh_label = "fresh mux" if (EXCITABLE_MEDIUM and EXCITABLE_MUX) else ("fresh readout" if EXCITABLE_MEDIUM else "random field")
    source_label = os.path.basename(seed_path) if (seed_path and os.path.isfile(seed_path)) else fresh_label
    with open(status_path, "w", encoding="utf-8") as f:
        json.dump({
            "run": "…",
            "status": "starting",
            "gen": 0,
            "total": int(CNN_TRAINING_EPOCHS),
            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
            "hist": [],
            "source": source_label,
            "map": "excitable mux" if (EXCITABLE_MEDIUM and EXCITABLE_MUX) else ("excitable max" if EXCITABLE_MEDIUM else "difference"),
            "notes": "mux A->C1/C2 (S>=0 / S<0)" if (EXCITABLE_MEDIUM and EXCITABLE_MUX) else ("target max(a,b), excitable medium" if EXCITABLE_MEDIUM else "target (a-b)/2"),
        }, f)
    env = os.environ.copy()
    env["CARGO_JOB_STATUS"] = status_path
    env.pop("CARGO_TRAIN_MAP", None)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--train"]
    if seed_path and os.path.isfile(seed_path):
        cmd.extend(["--model", seed_path])
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    write_job_status({"pid": proc.pid}, path=status_path)
    renderer._job_status = status_path
    renderer._view_run = None
    renderer._train_panel_t = 0.0
    renderer._live_jobs_t = 0.0
    renderer._train_jobs.append({"proc": proc, "status": status_path})
    renderer._train_proc = proc
    renderer.watching = True
    renderer._gen_user_moved = False
    renderer._gen_follow_sel = True
    renderer._watch_poll_t = 0.0
    print(f"Training job {job_id} started (pid {proc.pid})")
    print(f"Log: {log_path}")
    return proc


def train_map_specs():
    """Maps a training job or the viewer can select."""
    world = int(TRAIN_WORLD_SIZE)
    near = float(_default_train_orbit_radius(world))
    center = int(round((WORLD_SIZE // 2) * (world - 1) / max(1, WORLD_SIZE - 1)))
    far = float(max(near + 1.0, min(center - 2, world / 2 - 2)))
    # Enough ticks for several trips out to the far dest and back to the source.
    split_ticks = int(max(48, round(8 * (far + 4.0))))
    return (
        {"id": "near", "name": "East / West", "pads": (0, 2), "radius": near},
        {"id": "far", "name": "East / West far", "pads": (0, 2), "radius": far},
        {"id": "far4", "name": "Four dests far", "pads": (0, 1, 2, 3), "radius": far},
        {
            "id": "split",
            "name": "Near / far split",
            "mode": "split",
            "pads": (),
            "near": near,
            "far": far,
            "ticks": split_ticks,
        },
    )


def train_map_by_id(map_id):
    for spec in train_map_specs():
        if spec["id"] == map_id:
            return spec
    return None


def _current_train_map():
    return train_map_by_id(os.environ.get("CARGO_TRAIN_MAP"))


def place_viewer_map(om, map_id):
    """Reset the field and keep the adder ports. Map keys no longer move dests."""
    spec = train_map_by_id(map_id) or train_map_specs()[0]
    om.split_counts = False
    om.place_adder_ports()
    om.begin_episode()
    om.reset_on_arrival = False
    om.dest_pinned = True
    rend = globals().get("current_renderer")
    if rend is not None:
        rend.reset_on_arrival = False
    return spec


def _default_train_orbit_radius(world_size: int) -> float:
    """Same scaling CargoManager uses when world_size != WORLD_SIZE."""
    if world_size == WORLD_SIZE:
        return float(DEST_ORBIT_RADIUS)
    return float(max(2, int(round(DEST_ORBIT_RADIUS * (world_size - 1) / max(1, WORLD_SIZE - 1)))))


def _set_orbit_pad(om, pad_index: int):
    """Place dest on a discrete orbit pad (0 .. DEST_ORBIT_PERIOD-1). No angle jitter."""
    n = max(1, int(DEST_ORBIT_PERIOD))
    om.orbit_angle = (int(pad_index) % n) * om.orbit_omega
    om.update_orbit_dest(advance=False)


def _apply_orbit_radius(om, radius: float):
    om.orbit_radius = float(max(1, radius))
    om.update_orbit_dest(advance=False)


def _episode_max_time(orbit_radius: float, world_size: int = None) -> int:
    """Short episodes near dest; hard-cap below wrap-around path length."""
    world_size = RL_TRAIN_WORLD_SIZE if world_size is None else world_size
    # Even with walls, keep episodes short for fast iterations.
    need = int(12 + 10 * float(orbit_radius))
    return int(min(RL_MAX_TIME, max(16, need)))


def _sample_train_pad(failing_pads, n_pads: int) -> int:
    """Bias training toward pads that failed the last greedy sweep."""
    if failing_pads and random.random() < float(RL_FAIL_PAD_OVERSAMPLE):
        return int(random.choice(failing_pads))
    return int(random.randrange(max(1, n_pads)))


def _greedy_deposit_eval(cnn, world_size=None, max_time=None, orbit_radius=None):
    """
    Argmax eval over all orbit pads.
    Returns (mean_deposits_rounded, pads_with_ge_1_deposit, hit_mask).
    """
    world_size = RL_TRAIN_WORLD_SIZE if world_size is None else world_size
    if orbit_radius is None:
        orbit_radius = _default_train_orbit_radius(world_size)
    if max_time is None:
        max_time = _episode_max_time(orbit_radius)
    sense = _sense_steps_for_radius(orbit_radius)
    was_training = cnn.training
    cnn.eval()
    n_pads = max(1, int(DEST_ORBIT_PERIOD))
    totals = []
    with torch.no_grad():
        for pad in range(n_pads):
            sim = Simulation(enable_debug=False, world_size=world_size)
            om = sim.organism_manager
            om.cargo_cnn = cnn
            om._sense_steps = sense
            _apply_orbit_radius(om, orbit_radius)
            _set_orbit_pad(om, pad)
            for _ in range(max_time):
                om.step_rl(sample=False)
            totals.append(int(om.deposits))
    if was_training:
        cnn.train()
    mean_deps = int(round(sum(totals) / n_pads))
    hit_mask = [d >= 1 for d in totals]
    pads_hit = sum(1 for h in hit_mask if h)
    return mean_deps, pads_hit, hit_mask


def start_cnn_rl(load_latest=False):
    """REINFORCE: conv kernels as stochastic send policy; Δdist + deposit rewards."""
    r_end = (
        float(RL_ORBIT_RADIUS_END)
        if RL_ORBIT_RADIUS_END and RL_ORBIT_RADIUS_END > 0
        else _default_train_orbit_radius(RL_TRAIN_WORLD_SIZE)
    )
    n_pads = max(1, int(DEST_ORBIT_PERIOD))
    print("Starting CNN RL Training (kernels = policy)...")
    print(f"World={RL_TRAIN_WORLD_SIZE} episode_len≤{RL_MAX_TIME} episodes={RL_EPISODES}")
    print(f"Reward: {RL_DIST_REWARD_SCALE}*Δcloseness + {RL_DEPOSIT_REWARD}*deposit "
          f"+ {RL_HIDDEN_NEAR_DEST_REWARD}*hiddenNearDest; "
          f"auxDestDir={RL_AUX_DEST_DIR_COEF}; "
          f"γ={RL_GAMMA} entropy={RL_ENTROPY_COEF} lr={RL_LR}")
    print(f"T {RL_TEMPERATURE}→{RL_TEMPERATURE_END} (anneal after all greedy pads, "
          f"{RL_TEMPERATURE_ANNEAL_EPISODES} eps); EMA mom={RL_BASELINE_MOMENTUM}; "
          f"update_only_above_baseline={RL_UPDATE_ONLY_ABOVE_BASELINE}; "
          f"reinforce_require_deposit={RL_REINFORCE_REQUIRE_DEPOSIT}; "
          f"restore_on_pad_regress={RL_RESTORE_ON_PAD_REGRESS}; "
          f"cargoMoves=no-wrap")
    hold = "gate-on-all-pads" if RL_ORBIT_HOLD_UNTIL_ALL_PADS else "linear"
    print(f"Orbit radius curriculum {RL_ORBIT_RADIUS_START}→{r_end:g} ({hold}; "
          f"step={RL_ORBIT_RADIUS_STEP}; maxHold={RL_ORBIT_MAX_HOLD_EPISODES}; "
          f"failPadOver={RL_FAIL_PAD_OVERSAMPLE}; "
          f"sensePerR={RL_SENSE_STEPS_PER_RADIUS}) — dest pulse only, no GPS")
    print(f"Dest: 90°/delivery · source center · respawn on deposit · "
          f"start pad ~ U{{0..{n_pads - 1}}} (oversample failures)")

    cnn = CargoCNN(device)
    seeded_best = float('-inf')
    seeded_pads = -1
    seeded_pads_path = None
    if load_latest:
        loaded = load_latest_cnn()
        if loaded is not None:
            cnn = loaded
            print("Continuing RL from loaded checkpoint")
            # Recover high-water marks from filenames when possible.
            import re as _re
            for path in glob.glob('data/cnn_rl_*_best_*.pt'):
                m = _re.search(r'_best_([-\d.]+)\.pt$', path)
                if m:
                    seeded_best = max(seeded_best, float(m.group(1)))
            for path in glob.glob('data/cnn_rl_*_pads*_*.pt'):
                m = _re.search(r'_pads(\d+)_([-\d.]+)\.pt$', path)
                if m:
                    pads_n, ret_n = int(m.group(1)), float(m.group(2))
                    if pads_n > seeded_pads or (pads_n == seeded_pads and ret_n >= seeded_best):
                        seeded_pads = pads_n
                        seeded_pads_path = path
                        seeded_best = max(seeded_best, ret_n)
            if seeded_pads_path:
                print(f"Seeded pad elite: {seeded_pads}/{n_pads} from {seeded_pads_path}")

    for p in cnn.cppn.parameters():
        p.requires_grad = False
    params = list(cnn.conv1.parameters()) + list(cnn.conv2.parameters())
    for p in params:
        p.requires_grad = True
    optimizer = torch.optim.Adam(params, lr=RL_LR)

    run_id = str(uuid.uuid1())[:4]
    os.makedirs('data', exist_ok=True)
    best_return = seeded_best
    orbit_r = float(max(1.0, float(RL_ORBIT_RADIUS_START)))
    # Don't treat an in-RF pads elite as valid once we start out-of-RF.
    if int(round(orbit_r)) >= 2:
        best_greedy_pads = -1
        best_pads_path = None
        if seeded_pads_path:
            print(f"Ignoring seeded pad elite at out-of-RF orbitR={orbit_r:.2f}")
    else:
        best_greedy_pads = seeded_pads
        best_pads_path = seeded_pads_path
    ret_baseline = None  # EMA of episode return
    eps_at_r = 0
    failing_pads = list(range(n_pads))  # oversample all until first greedy sweep
    temp_anneal_start_ep = None  # set when greedyPads == n_pads

    for ep in range(1, RL_EPISODES + 1):
        anneal_from = temp_anneal_start_ep if temp_anneal_start_ep is not None else (ep + 10**9)
        temp = _rl_temperature_for_episode(ep, anneal_start_ep=anneal_from)
        ep_time = _episode_max_time(orbit_r)
        sim = Simulation(enable_debug=False, world_size=RL_TRAIN_WORLD_SIZE)
        sim.organism_manager.cargo_cnn = cnn
        om = sim.organism_manager
        om._rl_temperature = temp
        om._sense_steps = _sense_steps_for_radius(orbit_r)
        _apply_orbit_radius(om, orbit_r)
        pad = _sample_train_pad(failing_pads, n_pads)
        _set_orbit_pad(om, pad)

        transitions = []  # (log_prob, entropy, reward)
        aux_terms = []
        rmsd_sum = 0.0
        deposits_ep = 0

        cnn.train()
        for _t in range(ep_time):
            reward, log_prob, entropy, rmsd, deposited, aux_ce = om.step_rl(sample=True)
            deposits_ep += int(deposited)
            rmsd_sum += float(rmsd)
            if aux_ce is not None:
                aux_terms.append(aux_ce)
            if log_prob is not None:
                transitions.append((log_prob, entropy, reward))
            elif transitions:
                lp, ent, r0 = transitions[-1]
                transitions[-1] = (lp, ent, r0 + reward)

        if not transitions:
            if ep % RL_LOG_EVERY == 0:
                print(f"Ep {ep}/{RL_EPISODES}: no cargo actions")
            continue

        rewards_t = [r for (_lp, _e, r) in transitions]
        ep_return = sum(rewards_t)

        if ret_baseline is None:
            ret_baseline = ep_return
        else:
            ret_baseline = (
                RL_BASELINE_MOMENTUM * ret_baseline
                + (1.0 - RL_BASELINE_MOMENTUM) * ep_return
            )

        mean_rmsd = rmsd_sum / max(1, ep_time)
        did_update = False
        loss_val = float('nan')

        allow_pg = (not RL_UPDATE_ONLY_ABOVE_BASELINE) or ep_return >= float(ret_baseline) - 1e-6
        if RL_REINFORCE_REQUIRE_DEPOSIT and deposits_ep < 1:
            allow_pg = False

        if allow_pg or aux_terms:
            loss = None
            if allow_pg:
                returns = []
                G = 0.0
                for r in reversed(rewards_t):
                    G = r + RL_GAMMA * G
                    returns.append(G)
                returns.reverse()
                ret = torch.tensor(returns, dtype=torch.float32, device=device)
                ret = (ret - float(ret_baseline)) / (ret.std() + 1e-8)
                log_stack = torch.stack([lp for (lp, _e, _r) in transitions])
                ent_stack = torch.stack([e for (_lp, e, _r) in transitions])
                loss = -(log_stack * ret.detach()).mean() - RL_ENTROPY_COEF * ent_stack.mean()
            if aux_terms:
                # Coefs are applied inside step_rl (dest-dir + hidden-beacon).
                aux_loss = torch.stack(aux_terms).mean()
                loss = aux_loss if loss is None else (loss + aux_loss)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            did_update = True
            loss_val = float(loss.detach())

        if ep_return > best_return:
            best_return = ep_return
            best_path = f'data/cnn_rl_{run_id}_best_{best_return:.6f}.pt'
            torch.save(cnn.state_dict(), best_path)
            print(f"New best return={best_return:.3f} → {best_path}")

        eps_at_r += 1

        if ep % RL_LOG_EVERY == 0 or ep == 1:
            greedy_deps, greedy_pads, hit_mask = _greedy_deposit_eval(
                cnn, orbit_radius=orbit_r, max_time=ep_time,
            )
            failing_pads = [i for i, h in enumerate(hit_mask) if not h]
            pad_bits = "".join("1" if h else "0" for h in hit_mask)
            if greedy_pads > best_greedy_pads:
                best_greedy_pads = greedy_pads
                best_pads_path = f'data/cnn_rl_{run_id}_pads{best_greedy_pads}_{best_return:.6f}.pt'
                torch.save(cnn.state_dict(), best_pads_path)
                print(f"New best greedyPads={best_greedy_pads}/{n_pads} → {best_pads_path}")
            elif (
                RL_RESTORE_ON_PAD_REGRESS
                and best_pads_path is not None
                and (best_greedy_pads - greedy_pads) >= int(RL_RESTORE_REGRESS_MIN)
            ):
                cnn.load_state_dict(torch.load(best_pads_path, map_location=device, weights_only=True))
                print(
                    f"Restored pads elite ({best_greedy_pads}/{n_pads}) after "
                    f"regress to {greedy_pads}/{n_pads}"
                )
                greedy_deps, greedy_pads, hit_mask = _greedy_deposit_eval(
                    cnn, orbit_radius=orbit_r, max_time=ep_time,
                )
                failing_pads = [i for i, h in enumerate(hit_mask) if not h]
                pad_bits = "".join("1" if h else "0" for h in hit_mask)
            if best_greedy_pads >= n_pads and temp_anneal_start_ep is None:
                temp_anneal_start_ep = ep
                print(f"T anneal unlocked at ep {ep} (greedyPads={n_pads}/{n_pads})")
            upd = "upd" if did_update else "skip"
            # Log the radius actually used for this episode + greedy eval (before advance).
            print(
                f"Ep {ep}/{RL_EPISODES}: return={ep_return:.3f} bestRet={best_return:.3f} "
                f"deposits={deposits_ep} greedyDeps={greedy_deps} "
                f"greedyPads={greedy_pads}/{n_pads} padHits={pad_bits} "
                f"orbitR={orbit_r:.2f} meanRMSD={mean_rmsd:.3f} "
                f"T={temp:.3f} {upd} loss={loss_val:.4f}"
            )
            # Advance AFTER logging so orbitR in the Ep line matches the eval.
            if orbit_r < r_end - 1e-9:
                advanced = False
                if RL_ORBIT_HOLD_UNTIL_ALL_PADS:
                    if greedy_pads >= n_pads and eps_at_r >= int(RL_ORBIT_MIN_HOLD_EPISODES):
                        orbit_r = min(r_end, orbit_r + float(RL_ORBIT_RADIUS_STEP))
                        advanced = True
                        reason = "all-pads"
                    elif eps_at_r >= int(RL_ORBIT_MAX_HOLD_EPISODES):
                        orbit_r = min(r_end, orbit_r + 0.5 * float(RL_ORBIT_RADIUS_STEP))
                        advanced = True
                        reason = "max-hold"
                else:
                    r0 = float(max(1.0, float(RL_ORBIT_RADIUS_START)))
                    frac = min(1.0, (ep - 1) / max(1, int(RL_ORBIT_MAX_HOLD_EPISODES) - 1))
                    orbit_r = r0 + (r_end - r0) * frac
                if advanced:
                    print(f"Curriculum {reason}: next orbitR→{orbit_r:.2f} (held {eps_at_r} eps)")
                    eps_at_r = 0
                    failing_pads = list(range(n_pads))
                    best_greedy_pads = -1
                    best_pads_path = None
                    # Re-explore at the new radius; prior anneal was for the old RF regime.
                    temp_anneal_start_ep = None
                    print("Cleared pad elite + T anneal for new orbit radius")
                elif (
                    greedy_pads < n_pads
                    and eps_at_r >= int(RL_ORBIT_RETREAT_EPISODES)
                    and orbit_r > float(RL_ORBIT_RADIUS_START) + 1e-9
                ):
                    orbit_r = max(float(RL_ORBIT_RADIUS_START), orbit_r - float(RL_ORBIT_RADIUS_STEP))
                    print(f"Curriculum retreat: next orbitR→{orbit_r:.2f} (stuck {eps_at_r} eps)")
                    eps_at_r = 0
                    failing_pads = list(range(n_pads))
                    best_greedy_pads = -1
                    best_pads_path = None
                    temp_anneal_start_ep = None

        if ep % RL_SAVE_EVERY == 0 or ep == RL_EPISODES:
            path = f'data/cnn_rl_{run_id}_ep{ep}_{ep_return:.6f}.pt'
            torch.save(cnn.state_dict(), path)
            print(f"Saved model: {path}")

    print("\nRL training completed!")
    return cnn


def main():
    parser = argparse.ArgumentParser(description='Cargo lattice: route cargo source → dest (minimize RMSD)')
    parser.add_argument('--train', action='store_true', help='Train the field: excitable medium reads max(a, b) (EXCITABLE_MEDIUM), else the learned rule reads (a-b)/2')
    parser.add_argument('--train-rl', action='store_true', help='RL: train conv kernels as send policy')
    parser.add_argument('--graph', action='store_true', help='Show matplotlib graphs during --train')
    parser.add_argument('--load', action='store_true', help='Load latest saved model')
    parser.add_argument('--model', type=str, default=None, help='Checkpoint path (with --load)')
    args = parser.parse_args()

    if args.train_rl:
        if not args.load:
            clear_saved_networks()
        start_cnn_rl(load_latest=args.load)
        return

    if args.train and os.environ.get("CARGO_JOB_STATUS"):
        if EXCITABLE_MEDIUM and EXCITABLE_MUX:
            train_excitable_mux_job(seed_path=args.model)
        elif EXCITABLE_MEDIUM:
            train_excitable_job(seed_path=args.model)
        else:
            train_field_difference(seed_path=args.model)
        return

    glut.glutInit()
    glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB)
    left_margin = 520
    top_margin = 16
    bottom_margin = 360
    right_margin = 520
    render_size = int(VIEWER_WORLD_SIZE * PIXEL_SCALE_FACTOR)
    window_width = render_size + left_margin + right_margin
    window_height = render_size + top_margin + bottom_margin
    glut.glutInitWindowSize(window_width, window_height)
    glut.glutCreateWindow(b"Cargo Lattice")

    glEnable(GL_TEXTURE_2D)
    glClearColor(OPENGL_CLEAR_COLOR_R, OPENGL_CLEAR_COLOR_G, OPENGL_CLEAR_COLOR_B, OPENGL_CLEAR_COLOR_A)
    glViewport(0, 0, window_width, window_height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()

    simulation = Simulation(world_size=VIEWER_WORLD_SIZE)
    simulation.organism_manager.place_adder_ports()
    simulation.organism_manager.begin_episode()
    model_label = "excitable medium" if EXCITABLE_MEDIUM else "random CNN"
    if args.load:
        if args.model:
            try:
                loaded_cnn = load_cnn_checkpoint(args.model)
                print(f"Loaded model: {args.model}")
                base = os.path.basename(args.model).replace(".pt", "").replace(".pkl", "")
                model_label = base.replace("cnn_es_", "").replace("cnn_", "")
            except Exception as e:
                print(f"Couldn't load {args.model}: {e}")
                loaded_cnn = None
        else:
            loaded_cnn = load_latest_cnn()
            if loaded_cnn is not None:
                model_label = "latest checkpoint"
        if loaded_cnn is not None:
            simulation.organism_manager.cargo_cnn = loaded_cnn
            if getattr(loaded_cnn, "_weights_loaded", False):
                print("Using loaded model in simulation")
            else:
                print("Viewer is running a random field network")
                model_label = "random CNN"
        else:
            print("WARNING: --load failed; viewer is running a random CNN")

    renderer = Renderer(VIEWER_WORLD_SIZE)
    renderer.model_label = model_label
    if args.model and os.path.isfile(args.model):
        from es_hyperneat import gene_code_of_file
        renderer._playing_path = os.path.abspath(args.model)
        renderer.session = infer_library_session(args.model, model_label)
        renderer.gene_label = gene_code_of_file(args.model)
    renderer.left_margin = left_margin
    renderer.top_margin = top_margin
    renderer.bottom_margin = bottom_margin
    renderer.right_margin = right_margin
    input_handler = InputHandler(renderer)
    renderer._setup_opengl()
    renderer.opengl_initialized = True
    input_handler.print_controls()

    rendering_frequency = max(1, RENDERING_BASE_FPS // RENDERING_FPS)
    last_frame_time = time.time()

    global current_simulation, current_renderer, current_input_handler, main_args
    current_simulation = simulation
    current_renderer = renderer
    renderer.reset_trace(simulation)
    current_input_handler = input_handler
    main_args = args

    last_sim_data = None
    rendering_frame_counter = 0

    def display():
        if last_sim_data is not None:
            current_renderer.update_texture(current_renderer.last_image)
            logger = current_simulation.logger if hasattr(current_simulation, 'logger') else None
            current_renderer.render_opengl(last_sim_data, True, replay_mode, current_best_cnn, logger)

    def keyboard(key, x, y):
        global current_simulation
        if current_renderer.type_lib(key) or current_renderer.type_rate(key):
            glut.glutPostRedisplay()
            return
        digit = None
        if isinstance(key, (bytes, bytearray)) and len(key) == 1 and 49 <= key[0] <= 57:
            digit = key[0] - 48
        elif isinstance(key, int) and 49 <= key <= 57:
            digit = key - 48
        maps = train_map_specs()
        if digit is not None and 1 <= digit <= len(maps):
            current_renderer._viewer_map_req = maps[digit - 1]["id"]
            glut.glutPostRedisplay()
            return
        if key == 27:
            glut.glutLeaveMainLoop()
        elif key in (b'\t', 9):
            current_renderer.reset_on_arrival = not current_renderer.reset_on_arrival
            current_simulation.organism_manager.reset_on_arrival = current_renderer.reset_on_arrival
            state = "ON" if current_renderer.reset_on_arrival else "OFF"
            print(f"Episode reset on dest arrival: {state}")
        elif key == b'q':
            current_renderer.toggle_hidden_view()
        elif key == b'w':
            current_renderer.toggle_h1_view()
        elif key == b'd':
            current_renderer.toggle_disturbance_view()
        elif key == b'g':
            current_renderer.toggle_gradient_view()
        elif key == b'f':
            current_renderer.toggle_flux_view()
        elif key in (b'+', b'='):
            current_renderer._cargo_delta += 1
            current_renderer.paused = True
        elif key == b'-':
            current_renderer._cargo_delta -= 1
            current_renderer.paused = True
        elif key in (b'\r', b'\n'):
            current_renderer.play_selected()
        elif key == b'r':
            print("Reloading simulation...")
            current_simulation = Simulation(world_size=VIEWER_WORLD_SIZE)
            place_viewer_map(current_simulation.organism_manager, current_renderer.viewer_map)
            replay_path = current_renderer._playing_path or getattr(main_args, "model", None)
            loaded_cnn = None
            if replay_path:
                try:
                    loaded_cnn = load_cnn_checkpoint(replay_path)
                except Exception as e:
                    print(f"Couldn't load {replay_path}: {e}")
            elif main_args.load:
                loaded_cnn = load_latest_cnn()
            if loaded_cnn is not None:
                current_simulation.organism_manager.cargo_cnn = loaded_cnn
            current_renderer.reset_trace(current_simulation)
            print("Simulation reloaded")

    def idle():
        nonlocal rendering_frame_counter, last_sim_data, last_frame_time
        global current_simulation, current_renderer
        def show_frame(index):
            snap = current_renderer._frames[index]
            current_simulation.tick = int(snap["sim_tick"])
            current_simulation.organism_manager.restore_state(snap)
            current_renderer.trace_pos = index
            return current_simulation.frame()

        def step_forward():
            r = current_renderer
            if r.trace_pos < len(r._frames) - 1:
                return show_frame(r.trace_pos + 1)
            current_simulation.organism_manager.cargo_per_frame = float(r.cargo_per_frame)
            current_simulation.organism_manager.reset_on_arrival = bool(r.reset_on_arrival)
            data = current_simulation.update_simulation()
            snap = current_simulation.organism_manager.snapshot_state()
            snap["sim_tick"] = int(current_simulation.tick)
            r._frames.append(snap)
            r._note_disturbance(snap)
            r.trace.append(r._sample_trace(data))
            if len(r._frames) > 200:
                del r._frames[0]
                del r.trace[0]
            r.trace_pos = len(r._frames) - 1
            return data

        def step_back():
            if current_renderer.trace_pos <= 0:
                return last_sim_data
            return show_frame(current_renderer.trace_pos - 1)

        if replay_mode and hasattr(current_simulation, 'replay_simulation') and current_simulation.replay_simulation is not None:
            last_sim_data = current_simulation.replay_simulation.update_simulation()
        else:
            scrub = current_renderer._scrub_to
            current_renderer._scrub_to = None
            step = current_renderer._step
            current_renderer._step = 0
            now = time.time()
            if scrub is not None and current_renderer._frames:
                idx = max(0, min(len(current_renderer._frames) - 1, int(scrub)))
                last_sim_data = show_frame(idx)
                rendering_frame_counter = rendering_frequency
                step = 0
            def commit_live_frame():
                r = current_renderer
                if not r._frames:
                    return current_simulation.frame()
                snap = current_simulation.organism_manager.snapshot_state()
                snap["sim_tick"] = int(current_simulation.tick)
                r._frames[r.trace_pos] = snap
                del r._frames[r.trace_pos + 1:]
                data = current_simulation.frame()
                r.trace[r.trace_pos] = r._sample_trace(data)
                del r.trace[r.trace_pos + 1:]
                return data

            delta = current_renderer._cargo_delta
            current_renderer._cargo_delta = 0
            drive_req = current_renderer._drive_request
            current_renderer._drive_request = None
            cell = current_renderer._dest_cell
            current_renderer._dest_cell = None
            restart = current_renderer._restart
            current_renderer._restart = False
            if drive_req is not None:
                current_simulation.organism_manager.set_drive(drive_req[0], drive_req[1])
                if not restart:
                    last_sim_data = commit_live_frame()
                rendering_frame_counter = rendering_frequency
                step = 0
            if delta:
                om = current_simulation.organism_manager
                changed = False
                for _ in range(abs(int(delta))):
                    changed = (om.add_cargo() if delta > 0 else om.remove_cargo()) or changed
                if changed and not restart:
                    last_sim_data = commit_live_frame()
                rendering_frame_counter = rendering_frequency
                step = 0
            map_req = current_renderer._viewer_map_req
            current_renderer._viewer_map_req = None
            if map_req:
                spec = place_viewer_map(current_simulation.organism_manager, map_req)
                current_renderer.viewer_map = spec["id"]
                current_renderer.reset_trace(current_simulation)
                last_sim_data = current_simulation.frame()
                print(f"Viewer map: {spec['name']}")
                rendering_frame_counter = rendering_frequency
                step = 0
            if cell is not None:
                if current_simulation.organism_manager.toggle_dest(*cell) and not restart:
                    last_sim_data = commit_live_frame()
                rendering_frame_counter = rendering_frequency
                step = 0
            if current_renderer.watching and current_renderer._watch_run() is None:
                current_renderer.watching = False
                current_renderer._watch_label = ""
                current_renderer._watch_loaded = None
                current_renderer.view_map = None
            if current_renderer.watching and time.time() - current_renderer._watch_poll_t >= 1.0:
                current_renderer._watch_poll_t = time.time()
                panel = current_renderer._load_train_panel()
                run = current_renderer._watch_run()
                if run:
                    current_renderer._gen_index_t = 0.0
                    rows = current_renderer._indexed_gens(run, panel.get("hist") or [])
                    if rows:
                        latest = rows[-1]
                        if latest.get("path") and latest["path"] != current_renderer._watch_loaded:
                            try:
                                cnn = load_cnn_checkpoint(latest["path"])
                                current_renderer._playing_path = latest["path"]
                                current_renderer._watch_loaded = latest["path"]
                                current_renderer.session = run
                                current_renderer.gene_label = latest.get("gene") or "—"
                                current_renderer.model_label = f"gen {latest['gen']}  {latest.get('gene') or ''}".strip()
                                current_renderer._watch_label = f"Best of gen {latest['gen']}"
                                on_play(cnn)
                                print(f"Watching best of gen {latest['gen']}")
                            except Exception as e:
                                print(f"Couldn't watch {latest.get('path')}: {e}")
            if current_renderer._stop_request:
                current_renderer._stop_request = False
                live = current_renderer._live_jobs(force=True)
                sel = getattr(current_renderer, "_job_status", None)
                sel_abs = os.path.abspath(sel) if sel else None
                targets = [j for j in live if j.get("status_path") == sel_abs] or live
                stopped = 0
                for job in targets:
                    pid = job.get("pid")
                    if pid and _pid_alive(pid):
                        try:
                            os.killpg(pid, signal.SIGTERM)
                        except OSError:
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except OSError:
                                pass
                    write_job_status({"status": "stopped", "notes": "stopped"}, path=job.get("status_path"))
                    stopped += 1
                if stopped:
                    print(f"Stopped {stopped} training job{'s' if stopped != 1 else ''}")
                current_renderer._live_jobs_t = 0.0
                current_renderer._train_panel_t = 0.0
                rendering_frame_counter = rendering_frequency
                step = 0
            if current_renderer._train_request:
                current_renderer._train_request = False
                path = current_renderer._playing_path
                seed = path if path and os.path.isfile(path) else None
                _spawn_field_train(current_renderer, seed_path=seed)
                current_renderer.library_open = False
                current_renderer._map_menu = False
                rendering_frame_counter = rendering_frequency
                step = 0
            if current_renderer._new_job_request:
                current_renderer._new_job_request = False
                _spawn_field_train(current_renderer, seed_path=None)
                current_renderer.library_open = False
                current_renderer._map_menu = False
                rendering_frame_counter = rendering_frequency
                step = 0
            map_id = current_renderer._map_choice
            current_renderer._map_choice = None
            if map_id:
                path = current_renderer._map_menu_path or current_renderer._playing_path
                spec = train_map_by_id(map_id)
                if not path or not os.path.isfile(path) or spec is None:
                    print("No checkpoint to train from")
                else:
                    os.makedirs(os.path.join("data", "jobs"), exist_ok=True)
                    job_id = uuid.uuid4().hex[:8]
                    status_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.json"))
                    log_path = os.path.abspath(os.path.join("data", "jobs", f"{job_id}.log"))
                    with open(status_path, "w", encoding="utf-8") as f:
                        json.dump({
                            "run": "…",
                            "status": "starting",
                            "gen": 0,
                            "total": int(CNN_TRAINING_EPOCHS),
                            "best": 0.0, "deps": 0.0, "rmsd": 0.0, "pmin": 0.0, "pmax": 0.0,
                            "hist": [],
                            "map": spec["id"],
                            "notes": f"{spec['name']} from {os.path.basename(path)}",
                        }, f)
                    current_renderer._job_status = status_path
                    current_renderer._view_run = None
                    current_renderer._train_panel_t = 0.0
                    current_renderer._train_jobs.append({
                        "proc": None,
                        "status": status_path,
                        "source": os.path.basename(path),
                        "map": spec["id"],
                    })
                    env = os.environ.copy()
                    env["CARGO_JOB_STATUS"] = status_path
                    env["CARGO_TRAIN_MAP"] = spec["id"]
                    logf = open(log_path, "w", encoding="utf-8")
                    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--train", "--model", path]
                    current_renderer._train_proc = subprocess.Popen(
                        cmd,
                        cwd=os.path.dirname(os.path.abspath(__file__)),
                        env=env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    current_renderer._train_jobs[-1]["proc"] = current_renderer._train_proc
                    print(f"Training job {job_id} started from {path}")
                    print(f"Log: {log_path}")
                rendering_frame_counter = rendering_frequency
                step = 0
            if current_renderer._save_request:
                current_renderer._save_request = False
                try:
                    entry = save_model_to_library(
                        current_simulation.organism_manager.cargo_cnn,
                        current_renderer._playing_path,
                        current_renderer.model_label,
                        current_renderer.session,
                    )
                    current_renderer._library_cache = None
                    current_renderer.library_open = True
                    print(f"Saved library model: {entry['name']}")
                except Exception as e:
                    print(f"Couldn't save model: {e}")
                rendering_frame_counter = rendering_frequency
                step = 0
            load_id = current_renderer._load_library_id
            current_renderer._load_library_id = None
            if load_id:
                entry = next((e for e in load_library() if e.get("id") == load_id), None)
                if entry and os.path.isfile(entry.get("file", "")):
                    try:
                        cnn = load_cnn_checkpoint(entry["file"])
                        current_renderer._playing_path = entry["file"]
                        current_renderer.session = entry.get("session") or infer_library_session(None, entry.get("name"))
                        current_renderer.gene_label = entry.get("gene") or "—"
                        current_renderer.model_label = entry.get("name") or "model"
                        on_play(cnn)
                        print(f"Loaded library model: {entry.get('name')}")
                    except Exception as e:
                        print(f"Couldn't load {entry.get('file')}: {e}")
                rendering_frame_counter = rendering_frequency
                step = 0
            if restart:
                om = current_simulation.organism_manager
                om.begin_episode()
                om.ep_deliveries = 0
                current_simulation.tick = 0
                current_renderer.reset_trace(current_simulation)
                last_sim_data = current_simulation.frame()
                interval = 1.0 / max(1e-3, RENDERING_FPS * float(current_renderer.speed))
                current_renderer._next_step_at = now + interval
                rendering_frame_counter = rendering_frequency
                step = 0
            due = now >= getattr(current_renderer, "_next_step_at", 0.0)
            if step < 0:
                last_sim_data = step_back()
                rendering_frame_counter = rendering_frequency
            elif step > 0 or (not current_renderer.paused and due):
                last_sim_data = step_forward()
                interval = 1.0 / max(1e-3, RENDERING_FPS * float(current_renderer.speed))
                current_renderer._next_step_at = now + interval
                if step > 0:
                    rendering_frame_counter = rendering_frequency
        rendering_frame_counter += 1
        if rendering_frame_counter >= rendering_frequency and last_sim_data is not None:
            image_tensor = current_renderer.render(
                last_sim_data['terrain'],
                last_sim_data['topology'],
                last_sim_data['cargo'],
                last_sim_data.get('hidden_channels'),
                last_sim_data.get('source_mask'),
                last_sim_data.get('dest_mask'),
                last_sim_data.get('anode_value'),
                last_sim_data.get('cnn'),
            )
            current_renderer.last_image = image_tensor
            glut.glutPostRedisplay()
            rendering_frame_counter = 0
        last_frame_time = time.time()

    def on_play(cnn):
        global current_simulation
        om = current_simulation.organism_manager
        om.cargo_cnn = cnn
        place_viewer_map(om, getattr(current_renderer, "viewer_map", None))
        current_renderer.reset_trace(current_simulation)

    def special(key, x, y):
        if key == glut.GLUT_KEY_UP:
            current_renderer.move_gen(-1)
        elif key == glut.GLUT_KEY_DOWN:
            current_renderer.move_gen(1)
        glut.glutPostRedisplay()

    def mouse(button, state, x, y):
        if button in (3, 4):
            if state == glut.GLUT_DOWN and x >= current_renderer.left_margin + current_renderer.render_size:
                if current_renderer.library_open:
                    current_renderer.scroll_library(-3 if button == 3 else 3)
                else:
                    current_renderer.scroll_gens(-3 if button == 3 else 3)
                glut.glutPostRedisplay()
            return
        if button != glut.GLUT_LEFT_BUTTON:
            return
        if state == glut.GLUT_DOWN:
            cell = current_renderer.lattice_cell(x, y)
            if cell is not None:
                current_renderer._dest_cell = cell
            elif current_renderer.scrub_press(x, y):
                current_renderer._scrubbing = True
            elif current_renderer.anode_press(x, y):
                pass
            else:
                current_renderer.click_library(x, y) or current_renderer.click_range(x, y) or current_renderer.click_transport(x, y) or current_renderer.click_train(x, y)
            glut.glutPostRedisplay()
        else:
            current_renderer._scrubbing = False
            current_renderer._dragging_anode = None

    def motion(x, y):
        if current_renderer._scrubbing and current_renderer.scrub_at(x):
            glut.glutPostRedisplay()
        elif current_renderer._dragging_anode is not None and current_renderer.anode_drag(x):
            glut.glutPostRedisplay()

    current_renderer.on_play = on_play
    glut.glutDisplayFunc(display)
    glut.glutKeyboardFunc(keyboard)
    glut.glutSpecialFunc(special)
    glut.glutMouseFunc(mouse)
    glut.glutMotionFunc(motion)
    glut.glutIdleFunc(idle)
    if args.train:
        _spawn_field_train(current_renderer, seed_path=args.model)
    try:
        glut.glutMainLoop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    finally:
        print("Simulation ended")


if __name__ == "__main__":
    main()
