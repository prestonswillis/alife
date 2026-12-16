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

from .config import *
from .gpu_handler import GPUHandler
from .logger import Logger
from .input_handler import InputHandler
from .Grapher import Grapher
from . import oriented_conv

import OpenGL.GL as gl
import OpenGL.GLUT as glut
from OpenGL.GL import *
from OpenGL.GLUT import *

gpu_handler = GPUHandler()
device = gpu_handler.get_device()

current_best_cnn = None
replay_mode = False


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
    """Oriented CNN: cargo / source / dest / field → continuous field (tanh), one channel.

    The field is both memory (fed back next tick) and the signal cargo climbs
    (gradient ascent over the 8 neighbors). No send heads.
    """
    # E, SE, S, SW, W, NW, N, NE in 3×3 (ci, cj)
    _RING_CIJ = [(1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]
    _RING_DYDX = [(ci - 1, cj - 1) for ci, cj in _RING_CIJ]

    IN_CHANNELS = 2 + HIDDEN_CHANNELS  # cargo, dest, field (source removed: fixed landmark, no per-episode info)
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
        self.regenerate_from_cppn()
        self.to(device)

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
        # Fallback: load baked conv weights (ES-HyperNEAT / shape mismatch).
        self.load_state_dict(state_dict, strict=False)

    def _rotate_ring_8way(self, ring, rotation_matrix, inverse=False):
        bucket = (torch.round(rotation_matrix / (torch.pi / 4)) % 8).long()
        d_indices = torch.arange(8, device=ring.device).view(8, 1, 1)
        source_idx = (d_indices + bucket.unsqueeze(0)) % 8 if inverse else (d_indices - bucket.unsqueeze(0)) % 8
        return torch.gather(ring, 0, source_idx)

    @staticmethod
    def _activate(x):
        if CONV1_ACTIVATION == "gaussian":
            return torch.exp(-x * x)
        if CONV1_ACTIVATION == "relu":
            return torch.relu(x)
        raise ValueError(f"unknown CONV1_ACTIVATION {CONV1_ACTIVATION!r}")

    def forward(self, cargo, source_mask, dest_mask, field, rotation_matrix):
        """Returns the new continuous field (HIDDEN_CHANNELS, H, W) in (-1, 1)."""
        # source_mask is accepted for call-site compatibility but not fed to the network.
        dest_in = dest_mask * float(DEST_INPUT_GAIN)
        input_channels = torch.cat([
            cargo.unsqueeze(0),
            dest_in.unsqueeze(0),
            field,
        ], dim=0)
        x = oriented_conv.conv1_forward(
            input_channels, self.conv1.weight, self.conv1.bias, rotation_matrix, self._bucket_offsets,
        )
        x = self._activate(x)
        x = self.conv2(x.unsqueeze(0)).squeeze(0)
        return torch.tanh(x[:self.OUT_CHANNELS])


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
    from .config import DEVICE_TYPE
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


def _evaluate_cnn_worker(args):
    """Evaluate: softmin_pad(DEPOSIT*deps − EPS*meanRMSD)."""
    cnn_state_dict = args[0]
    world_size = args[1]
    max_time = args[2]
    collect_tick_data = args[4]
    layout_seeds = args[5] if len(args) > 5 else None

    global _worker_device
    # ES-HyperNEAT: pickled NEAT genome → substrate phenotype
    if isinstance(cnn_state_dict, dict) and cnn_state_dict.get("_es_hyperneat"):
        from .es_hyperneat import CargoESPolicy
        cnn = CargoESPolicy(_worker_device)
        cnn.load_state_dict(cnn_state_dict)
    else:
        cnn = CargoCNN(_worker_device)
        conv_state = {
            k: v for k, v in cnn_state_dict.items()
            if k.startswith("conv1.") or k.startswith("conv2.")
        }
        if conv_state:
            cnn.load_state_dict(conv_state, strict=False)
        else:
            cnn.load_genome(cnn_state_dict)

    seeds = list(layout_seeds) if layout_seeds else [None]
    layout_scores = []
    layout_deps = []
    layout_rmsds = []
    tick_data = []
    map_spec = args[6] if len(args) > 6 else None
    if map_spec:
        pad_indices = tuple(int(p) for p in map_spec["pads"])
        map_radius = map_spec.get("radius")
    else:
        pad_indices = _fitness_pad_indices()
        map_radius = None
    for seed in seeds:
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        pad_scores = []
        pad_deps = []
        pad_rmsds = []
        for pad in pad_indices:
            # Fresh world per pad start (cleared hidden). One dest; deposit ends episode.
            sim = Simulation(enable_debug=False, world_size=world_size)
            om = sim.organism_manager
            if hasattr(cnn, "reset"):
                cnn.reset()
            om.cargo_cnn = cnn
            om.freeze_orbit = True
            _set_orbit_pad(om, pad)
            if map_radius is not None:
                _apply_orbit_radius(om, map_radius)
            rmsd_sum = 0.0
            data = None
            ticks_run = 0
            deliver_tick = None
            for t in range(max_time):
                deps_before = int(om.deposits)
                data = sim.update_simulation()
                rmsd = float(data['rmsd'])
                rmsd_sum += rmsd
                ticks_run = t + 1
                if deliver_tick is None and int(om.deposits) > deps_before:
                    deliver_tick = t + 1
                if collect_tick_data and pad == 0 and t % 10 == 0:
                    n_cargo = float(om.cargo.sum().item())
                    deps_now = float(om.deposits)
                    tick_data.append((t, rmsd, n_cargo, deps_now, 0.0, n_cargo))
                if CNN_END_EPISODE_ON_DEPOSIT and int(om.deposits) > deps_before:
                    break
            mean_rmsd = rmsd_sum / max(1, ticks_run)
            deps = int(om.deposits)
            pad_scores.append(_pad_fitness(deps, mean_rmsd, deliver_tick, max_time))
            pad_deps.append(deps)
            pad_rmsds.append(mean_rmsd)
            del sim
        layout_scores.append(_aggregate_pad_scores(pad_scores, pad_deps))
        layout_deps.append(sum(pad_deps) / len(pad_deps))
        layout_rmsds.append(sum(pad_rmsds) / len(pad_rmsds))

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
                    "pads": tuple(spec["pads"]),
                    "radius": float(spec["radius"]),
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
        pads = _fitness_pad_indices()
        print(f"Eval: world={self.world_size} ticks≤{self.max_time} "
              f"layouts={CNN_FITNESS_LAYOUTS} pads={list(pads)} (E/W) "
              f"fixed_seed={CNN_FITNESS_LAYOUT_SEED}")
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
        from .es_hyperneat import ESHyperNEATPopulation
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
        from .es_hyperneat import ES_VERSION, es_params
        mode = "ES-HyperNEAT (QuadTree)" if ES_EVOLVABLE_SUBSTRATE else "HyperNEAT (CPPN→CNN)"
        print(f"\nStarting {mode} - {self.epochs} generations")
        if ES_EVOLVABLE_SUBSTRATE:
            print(f"NEAT pop={ES_POPULATION_SIZE} substrate={ES_VERSION} params={es_params(ES_VERSION)}")
        else:
            print(f"NEAT pop={ES_POPULATION_SIZE} · CPPN heads → CargoCNN kernels (GPU)")
        pads = _fitness_pad_indices()
        print(f"Eval: world={self.world_size} ticks≤{self.max_time} "
              f"layouts={CNN_FITNESS_LAYOUTS} pads={list(pads)} (E/W) "
              f"fixed_seed={CNN_FITNESS_LAYOUT_SEED}")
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
        self.tick = 0
        self.spawn_if_empty = True
        self.dest_pinned = False
        self.reset_on_arrival = True
        self.cargo_per_frame = 0.0
        self._spawn_acc = 0.0
        self._cargo_cnn = CargoCNN(device)
        self.energy_distribution_cnn = self._cargo_cnn

    @property
    def cargo_cnn(self):
        return self._cargo_cnn

    @cargo_cnn.setter
    def cargo_cnn(self, cnn):
        self._cargo_cnn = cnn
        self.energy_distribution_cnn = cnn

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
        if not bool(occupied.any().item()):
            return

        ys = torch.arange(H, device=dev).view(H, 1).expand(H, H)
        xs = torch.arange(H, device=dev).view(1, H).expand(H, H)
        lin = ys * H + xs
        big = H * H
        sentinel = 8 * big
        none = torch.full((H, H), sentinel, dtype=torch.long, device=dev)

        dy = torch.zeros((H, H), dtype=torch.long, device=dev)
        dx = torch.zeros((H, H), dtype=torch.long, device=dev)
        for k, (kdy, kdx) in enumerate(CargoCNN._RING_DYDX):
            sel = dirs == k
            dy = torch.where(sel, torch.full_like(dy, kdy), dy)
            dx = torch.where(sel, torch.full_like(dx, kdx), dx)
        ny = ys + dy
        nx = xs + dx
        inb = (dirs >= 0) & (dirs < 8) & (ny >= 0) & (ny < H) & (nx >= 0) & (nx < H)
        ny_c = ny.clamp(0, H - 1)
        nx_c = nx.clamp(0, H - 1)
        # Occupancy is the pre-move grid, so two cargos cannot swap through each other.
        can = occupied & inb & ~occupied[ny_c, nx_c]

        # Lowest ring index wins a shared target; lin breaks an equal-index tie
        # the way the old row-major scan did (strict <, first writer keeps it).
        key = torch.where(can, dirs * big + lin, none)
        claim = none.clone()
        for k, (kdy, kdx) in enumerate(CargoCNN._RING_DYDX):
            pad = torch.full((H + 2, H + 2), sentinel, dtype=torch.long, device=dev)
            pad[1:H + 1, 1:H + 1] = torch.where(can & (dirs == k), key, none)
            claim = torch.minimum(claim, pad[1 - kdy:1 - kdy + H, 1 - kdx:1 - kdx + H])

        pad_claim = torch.full((H + 2, H + 2), sentinel, dtype=torch.long, device=dev)
        pad_claim[1:H + 1, 1:H + 1] = claim
        wins = can & (key == pad_claim[1 + ny_c, 1 + nx_c])

        new_cargo = torch.where(wins, torch.zeros_like(self.cargo), self.cargo)
        new_receive = torch.where(wins, torch.full_like(self.receive_dir, -1), self.receive_dir)
        for k, (kdy, kdx) in enumerate(CargoCNN._RING_DYDX):
            pad = torch.zeros((H + 2, H + 2), dtype=torch.bool, device=dev)
            pad[1:H + 1, 1:H + 1] = wins & (dirs == k)
            hit = pad[1 - kdy:1 - kdy + H, 1 - kdx:1 - kdx + H]
            new_cargo = torch.where(hit, torch.ones_like(new_cargo), new_cargo)
            new_receive = torch.where(hit, torch.full_like(new_receive, (k + 4) % 8), new_receive)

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
        self.rotation_matrix.zero_()
        quarter = math.pi / 4.0
        ys, xs = torch.where(self.receive_dir >= 0)
        for i in range(ys.numel()):
            y = int(ys[i].item())
            x = int(xs[i].item())
            face = (int(self.receive_dir[y, x].item()) + 4) % 8
            self.rotation_matrix[y, x] = face * quarter

    def begin_episode(self, pad_index=None):
        """Fresh cargo/hidden for a new episode; optionally snap dest to a pad."""
        self.spawn_if_empty = True
        self._spawn_acc = 0.0
        self.cargo.zero_()
        self.hidden_channels.zero_()
        self.receive_dir.fill_(-1)
        self.rotation_matrix.zero_()
        self.deposits = 0
        self.tick = 0
        if pad_index is not None:
            _set_orbit_pad(self, int(pad_index))
        self.auto_pick()

    def snapshot_state(self):
        """Copy of the mutable episode state, for viewer step-back."""
        return {
            "cargo": self.cargo.clone(),
            "hidden": self.hidden_channels.clone(),
            "receive_dir": self.receive_dir.clone(),
            "rotation": self.rotation_matrix.clone(),
            "dest_mask": self.dest_mask.clone(),
            "deposits": int(self.deposits),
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
        self.tick = int(snap["tick"])
        self.orbit_angle = float(snap["orbit_angle"])
        self.dest_xy = tuple(snap["dest_xy"])
        self.ep_deliveries = int(snap["ep_deliveries"])

    def step(self):
        """One cargo tick. Returns rmsd after the step (episode fitness computed in worker)."""
        self.auto_pick()
        self.spawn_continuous()
        deps_before = int(self.deposits)
        self.update_cell_rotations()
        with torch.no_grad():
            field = self.cargo_cnn(
                self.cargo, self.source_mask, self.dest_mask, self.hidden_channels, self.rotation_matrix,
            )
        # Continuous field is both memory (next tick input) and the gradient cargo climbs.
        self.hidden_channels = field.detach()
        self.apply_gradient_handoff(field[0].detach())
        # Drop on the landing tick (same timing as step_rl reward credit)
        self.auto_drop()
        # No 90° hop: deposit ends the episode — clear hidden and respawn for a new try.
        if (
            getattr(self, "reset_on_arrival", True)
            and (not DEST_ADVANCE_ON_DEPOSIT)
            and int(self.deposits) > deps_before
        ):
            pad = int(round(self.orbit_angle / max(1e-9, self.orbit_omega))) % max(1, int(DEST_ORBIT_PERIOD))
            kept_deps = int(self.deposits)
            if getattr(self, "dest_pinned", False):
                # Viewer placed these dests. Reset cargo and the field, keep the dests.
                self.begin_episode()
                self.deposits = kept_deps
            elif getattr(self, "freeze_orbit", False):
                self.begin_episode(pad_index=pad)
            else:
                # Viewer walks the selected map's dests. Two-dest maps swap once, then
                # the next episode starts on a random dest. Four-dest maps step 90°.
                pads = list(getattr(self, "viewer_pads", None) or _fitness_pad_indices())
                self.ep_deliveries = getattr(self, "ep_deliveries", 0) + 1
                if len(pads) > 2:
                    nxt = pads[(pads.index(pad) + 1) % len(pads)] if pad in pads else pads[0]
                elif self.ep_deliveries == 1:
                    nxt = pads[(pads.index(pad) + 1) % len(pads)] if pad in pads else pads[0]
                else:
                    self.ep_deliveries = 0
                    nxt = random.choice(pads)
                self.begin_episode(pad_index=nxt)
            self.deposits = kept_deps  # cumulative for display; fitness worker breaks before this path
        else:
            self.auto_pick()
        rmsd = self.cargo_rmsd()
        self.tick += 1
        return rmsd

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
        rmsd = self.organism_manager.step()
        self.logger.update_fps()
        if self.enable_debug and self.tick % DEBUG_PRINT_INTERVAL == 0:
            n = float(self.organism_manager.cargo.sum().item())
            self.logger.log_tick(
                self.tick, 0, self.logger.get_debug_info(), None, None,
                n, float(self.organism_manager.deposits), n,
            )
        if self.enable_debug and self.tick % GPU_CACHE_CLEAR_INTERVAL == 0:
            gpu_handler.clear_cache()
        self.tick += 1
        return self.frame(rmsd)

    def frame(self, rmsd=None):
        """Display dict for the current state, without stepping."""
        if rmsd is None:
            rmsd = self.organism_manager.cargo_rmsd()
        deposits = self.organism_manager.deposits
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
            'rmsd': rmsd,
            'neg_rmsd': -rmsd,
            'deposits': deposits,
            'tick': int(self.organism_manager.tick),
            'fitness': -rmsd,  # tick proxy; episode fitness adds deposit bonus in worker
            'source_mask': self.organism_manager.source_mask,
            'dest_mask': self.organism_manager.dest_mask,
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
        self.disturbance_view_enabled = True
        self.gradient_view_enabled = True
        self.last_image = None
        self.model_label = "random CNN"
        self.gene_label = "—"
        self._gen_sel = 0
        self._gen_scroll = 0
        self._gen_follow_sel = True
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
        self._stop_request = False
        self._train_proc = None
        self._train_jobs = []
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
        print(f"Hidden channel colors: {'ON' if self.hidden_view_enabled else 'OFF'}")

    def toggle_disturbance_view(self):
        self.disturbance_view_enabled = not self.disturbance_view_enabled
        print(f"Disturbance: {'ON' if self.disturbance_view_enabled else 'OFF'}")

    def toggle_gradient_view(self):
        self.gradient_view_enabled = not self.gradient_view_enabled
        print(f"Gradient highlight: {'ON' if self.gradient_view_enabled else 'OFF'}")

    def _disturbance_map(self):
        """Decaying trail of |Δh| up to the playhead.

        A delivery resets the episode (tick drops, dest jumps). That jump is
        not a traveling signal, so the trail stops there.
        """
        frames = self._frames
        i = int(self.trace_pos)
        if i <= 0 or i >= len(frames):
            return None
        h0 = frames[i]["hidden"]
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
            trail = trail + weight * (newer["hidden"][0] - older["hidden"][0]).abs()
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
        Align: correlation of h with negative distance to dest (stimulus slope).
        AC: mean lag-1 autocorrelation (smooth structure vs speckle).
        """
        low = torch.nn.functional.avg_pool2d(h[None, None], 3, stride=1, padding=1)[0, 0]
        resid = h - low
        sig = float(low.var(unbiased=False).item())
        noi = float(resid.var(unbiased=False).item())
        snr = 10.0 * math.log10((sig + 1e-8) / (noi + 1e-8))
        frac = sig / (sig + noi + 1e-8)

        def _corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            return float((a * b).sum() / (a.norm() * b.norm() + 1e-8))

        ac = 0.5 * (_corr(h[:, :-1], h[:, 1:]) + _corr(h[:-1, :], h[1:, :]))
        align = 0.0
        if dest_mask is not None and float(dest_mask.sum().item()) > 0.5:
            H, W = h.shape
            ys, xs = torch.where(dest_mask > 0.5)
            dy, dx = float(ys[0].item()), float(xs[0].item())
            yy = torch.arange(H, device=h.device, dtype=h.dtype).view(H, 1).expand(H, W)
            xx = torch.arange(W, device=h.device, dtype=h.dtype).view(1, W).expand(H, W)
            stim = -torch.sqrt((yy - dy) ** 2 + (xx - dx) ** 2)
            align = _corr(h, stim)
        return snr, align, frac, ac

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

    def _sample_trace(self, data):
        align, snr = 0.0, 0.0
        hc = data.get("hidden_channels") if data else None
        if hc is not None and hc.numel() > 0:
            snr, align, _, _ = self._field_signal_metrics(hc[0].detach(), data.get("dest_mask"))
        rmsd = float(data.get("rmsd", 0.0)) if data else 0.0
        return (rmsd, align, snr)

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
            proc = getattr(self, "_train_proc", None)
            if proc is not None and proc.poll() is not None and panel["status"] in ("starting", "running"):
                panel["status"] = "done"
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
            from .es_hyperneat import gene_code_of_file
            rows = []
            if run_id and run_id != "—" and os.path.isdir("data"):
                pat = re.compile(rf"^cnn_es_{re.escape(run_id)}_gen(\d+)_([-\d.]+)\.pt$")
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
                        if not self.watching:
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

    def _render_transport(self, cargo_count=0):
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
        cy = sy + sh + 8
        cw_btn, ch_btn = 108, 32
        row_w = cw_btn * 2 + 72 + gap * 2
        cx = self.left_margin + max(0, (self.render_size - row_w) // 2)
        self._draw_rect(cx, cy, cw_btn, ch_btn, (0.10, 0.14, 0.20, 1.0))
        self._draw_border(cx, cy, cw_btn, ch_btn, (0.28, 0.40, 0.52, 1.0))
        self._text(cx + 14, cy + 21, "- CARGO", (0.88, 0.93, 0.98, 1.0), max_chars=10)
        self._transport_hits.append((cx, cy, cw_btn, ch_btn, "cminus"))
        count_x = cx + cw_btn + gap
        self._draw_rect(count_x, cy, 72, ch_btn, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(count_x, cy, 72, ch_btn, (0.28, 0.40, 0.52, 1.0))
        self._text(count_x + 22, cy + 21, str(int(cargo_count)), (0.98, 0.86, 0.35, 1.0), max_chars=4, font=glut.GLUT_BITMAP_9_BY_15)
        plus_x = count_x + 72 + gap
        self._draw_rect(plus_x, cy, cw_btn, ch_btn, (0.10, 0.14, 0.20, 1.0))
        self._draw_border(plus_x, cy, cw_btn, ch_btn, (0.28, 0.40, 0.52, 1.0))
        self._text(plus_x + 14, cy + 21, "+ CARGO", (0.88, 0.93, 0.98, 1.0), max_chars=10)
        self._transport_hits.append((plus_x, cy, cw_btn, ch_btn, "cplus"))
        fy = cy + ch_btn + 8
        self._draw_rect(cx, fy, 48, ch_btn, (0.10, 0.14, 0.20, 1.0))
        self._draw_border(cx, fy, 48, ch_btn, (0.28, 0.40, 0.52, 1.0))
        self._text(cx + 18, fy + 21, "-", (0.88, 0.93, 0.98, 1.0), max_chars=2)
        self._transport_hits.append((cx, fy, 48, ch_btn, "rate-"))
        rate_x = cx + 48 + gap
        rate_w = row_w - 96 - gap * 2
        editing = self._rate_edit is not None
        self._draw_rect(rate_x, fy, rate_w, ch_btn, (0.12, 0.18, 0.26, 1.0) if editing else (0.08, 0.105, 0.155, 1.0))
        self._draw_border(rate_x, fy, rate_w, ch_btn, (0.55, 0.88, 1.0, 1.0) if editing else (0.28, 0.40, 0.52, 1.0))
        rate_label = (self._rate_edit + "_") if editing else f"{self.cargo_per_frame:.2f} / frame"
        self._text(rate_x + 12, fy + 21, rate_label, (0.92, 0.97, 1.0, 1.0) if editing else (0.55, 0.88, 1.0, 1.0), max_chars=16)
        self._transport_hits.append((rate_x, fy, rate_w, ch_btn, "rateedit"))
        rate_plus_x = rate_x + rate_w + gap
        self._draw_rect(rate_plus_x, fy, 48, ch_btn, (0.10, 0.14, 0.20, 1.0))
        self._draw_border(rate_plus_x, fy, 48, ch_btn, (0.28, 0.40, 0.52, 1.0))
        self._text(rate_plus_x + 18, fy + 21, "+", (0.88, 0.93, 0.98, 1.0), max_chars=2)
        self._transport_hits.append((rate_plus_x, fy, 48, ch_btn, "rate+"))
        ry = fy + ch_btn + 8
        rw = row_w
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

    def _live_jobs(self):
        """Training processes this viewer still has running."""
        live = []
        for job in getattr(self, "_train_jobs", []):
            proc = job.get("proc")
            if proc is None or proc.poll() is not None:
                continue
            info = {
                "run": "…",
                "gen": 0,
                "total": 0,
                "source": job.get("source") or "model",
                "map": job.get("map") or "",
            }
            path = job.get("status")
            if path:
                info["status_path"] = os.path.abspath(path)
            if path and os.path.isfile(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        data = json.load(f)
                except (OSError, json.JSONDecodeError):
                    data = None
                if isinstance(data, dict):
                    info["run"] = str(data.get("run") or "…")
                    info["gen"] = int(data.get("gen") or 0)
                    info["total"] = int(data.get("total") or 0)
                    if data.get("map"):
                        info["map"] = str(data.get("map"))
            live.append(info)
        return live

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
        live = set()
        for job in getattr(self, "_train_jobs", []):
            proc = job.get("proc")
            path = job.get("status")
            if proc is not None and proc.poll() is None and path:
                live.add(os.path.abspath(path))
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
        """Run id of the newest training job that is still alive."""
        for job in reversed(self._live_jobs()):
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
        watch_w = 88
        training_live = any(
            job.get("proc") is not None and job["proc"].poll() is None
            for job in getattr(self, "_train_jobs", [])
        )
        if training_live:
            stop_w = 64
            stop_x = btn_x - 8 - stop_w
            self._draw_rect(stop_x, btn_y, stop_w, btn_h, (0.32, 0.12, 0.14, 1.0))
            self._draw_border(stop_x, btn_y, stop_w, btn_h, (0.90, 0.35, 0.38, 1.0))
            self._text(stop_x + 12, btn_y + 14, "STOP", (1.0, 0.62, 0.58, 1.0), max_chars=6)
            self._lib_hits.append((stop_x, btn_y, stop_w, btn_h, "stop", None))
        if training_live:
            watch_x = btn_x - 8 - 64 - 8 - watch_w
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
        self._text(col2, y + 18, "BEST FITNESS", lbl, max_chars=16)
        self._text(col2, y + 36, f"{panel['best']:.3f}", (0.30, 0.92, 0.60, 1.0), max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(x0 + pad + 10, y + 62, "BEST DEPS", lbl, max_chars=14)
        self._text(x0 + pad + 10, y + 80, f"{panel['deps']:.2f}", val, max_chars=14)
        self._text(col2, y + 62, "BEST RMSD", lbl, max_chars=14)
        self._text(col2, y + 80, f"{panel['rmsd']:.3f}", (0.98, 0.82, 0.35, 1.0), max_chars=14)
        self._text(x0 + pad + 10, y + 100, f"pop {panel['pmin']:.2f} … {panel['pmax']:.2f}", lbl, max_chars=36)

        hist = panel["hist"]
        best_s = [h[1] for h in hist]
        deps_s = [h[2] for h in hist]
        rmsd_s = [h[3] for h in hist]
        min_s = [h[4] for h in hist]
        max_s = [h[5] for h in hist]
        rows_for_range = self._indexed_gens(panel["run"], hist)
        self._gen_rows = rows_for_range
        if rows_for_range and self._playing_path:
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
        self._text(x0 + pad + 10, y + 16, "BEST FITNESS", lbl, max_chars=16)
        self._text(x0 + pad + 130, y + 16, "best", (0.20, 0.82, 0.95, 1.0), max_chars=6)
        self._text(x0 + pad + 178, y + 16, "pop max", (0.30, 0.92, 0.60, 1.0), max_chars=8)
        self._text(x0 + pad + 250, y + 16, "pop min", (0.55, 0.62, 0.74, 1.0), max_chars=8)
        gx, gy, gw, gh = x0 + pad + 10, y + 26, cw - 20, fit_h - 44
        if best_s:
            lo = min(min_s + best_s + max_s)
            hi = max(min_s + best_s + max_s)
            pad_y = 0.05 * (hi - lo + 1e-6)
            self._sparkline(gx, gy, gw, gh, best_s, lo - pad_y, hi + pad_y, (0.20, 0.82, 0.95, 0.95))
            self._sparkline(gx, gy, gw, gh, max_s, lo - pad_y, hi + pad_y, (0.30, 0.92, 0.60, 0.9), fill_bg=False)
            self._sparkline(gx, gy, gw, gh, min_s, lo - pad_y, hi + pad_y, (0.55, 0.62, 0.74, 0.9), fill_bg=False)
            self._mark_hist_range(gx, gy, gw, gh, len(best_s), i0, i1)

        y += fit_h + 10
        half = (cw - 8) // 2
        box_h = 110
        self._draw_rect(x0 + pad, y, half, box_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, half, box_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 8, y + 16, "DEPS / PAD", lbl, max_chars=12)
        if deps_s:
            dx, dy, dw, dh = x0 + pad + 8, y + 24, half - 16, box_h - 42
            self._sparkline(dx, dy, dw, dh, deps_s, 0.0, 1.0, (0.30, 0.92, 0.60, 0.95))
            self._mark_hist_range(dx, dy, dw, dh, len(deps_s), i0, i1)
        rx = x0 + pad + half + 8
        self._draw_rect(rx, y, half, box_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(rx, y, half, box_h, (0.16, 0.22, 0.32, 1.0))
        self._text(rx + 8, y + 16, "MEAN RMSD", lbl, max_chars=12)
        if rmsd_s:
            mx, my, mw, mh = rx + 8, y + 24, half - 16, box_h - 42
            self._sparkline(mx, my, mw, mh, rmsd_s, 0.0, max(8.0, max(rmsd_s)), (0.98, 0.82, 0.35, 0.95))
            self._mark_hist_range(mx, my, mw, mh, len(rmsd_s), i0, i1)

        y += box_h + 10
        rows = rows_for_range
        shown = rows[self._gen_scroll:self._gen_scroll + vis]
        table_h = 36 + 18 * vis
        self._draw_rect(x0 + pad, y, cw, table_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(x0 + pad, y, cw, table_h, (0.16, 0.22, 0.32, 1.0))
        self._text(x0 + pad + 10, y + 16, "BEST GENOME", lbl, max_chars=14)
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
            self._text(x0 + pad + 168, yy, f"{row['fit']:.2f}", val, max_chars=8)
            self._text(x0 + pad + 250, yy, f"d {row['deps']:.2f}", lbl, max_chars=8)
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
        self._text(pad + 10, 27, "CARGO LATTICE", (0.92, 0.96, 1.0, 1.0), max_chars=24, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(pad + 10, 44, f"GENE {self.gene_label}", (0.55, 0.95, 0.72, 1.0), max_chars=24, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(pad + 10, 60, self.model_label, (0.50, 0.64, 0.80, 1.0), max_chars=32)
        save_x = pw - pad - 58
        train_x = save_x - 8 - 64
        training = any(
            job.get("proc") is not None and job["proc"].poll() is None
            for job in getattr(self, "_train_jobs", [])
        )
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
        deps = int(simulation_data.get('deposits', 0)) if simulation_data else 0
        tick = int(simulation_data.get('tick', 0)) if simulation_data else 0
        snr, align, struct_frac, ac = 0.0, 0.0, 0.0, 0.0
        if simulation_data and simulation_data.get('hidden_channels') is not None:
            hc = simulation_data['hidden_channels']
            if hc.numel() > 0:
                snr, align, struct_frac, ac = self._field_signal_metrics(
                    hc[0].detach(), simulation_data.get('dest_mask'),
                )

        rmsd_vals = [t[0] for t in self.trace]
        align_vals = [t[1] for t in self.trace]
        snr_vals = [t[2] for t in self.trace]
        cursor = self.trace_pos

        # Telemetry card (2x2 metric grid)
        y = 76
        card_h = 92
        self._draw_rect(pad, y, cw, card_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, card_h, (0.16, 0.22, 0.32, 1.0))
        col2 = pad + cw // 2 + 4
        lbl_col = (0.48, 0.58, 0.72, 1.0)
        val_col = (0.92, 0.95, 1.0, 1.0)
        dep_col = (0.30, 0.92, 0.60, 1.0) if deps > 0 else (0.70, 0.76, 0.84, 1.0)

        self._text(pad + 10, y + 18, "DEPOSITS", lbl_col, max_chars=14)
        self._text(pad + 10, y + 36, f"{deps}", dep_col, max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)
        self._text(col2, y + 18, "RMSD", lbl_col, max_chars=14)
        self._text(col2, y + 36, f"{rmsd:.2f}", (0.98, 0.82, 0.35, 1.0), max_chars=14, font=glut.GLUT_BITMAP_9_BY_15)

        self._text(pad + 10, y + 60, "EP TICK", lbl_col, max_chars=14)
        self._text(pad + 10, y + 77, f"{tick}", val_col, max_chars=14)
        self._text(col2, y + 60, "FPS", lbl_col, max_chars=14)
        self._text(col2, y + 77, f"{fps:.1f}", val_col, max_chars=14)

        # RMSD sparkline card
        y += card_h + 10
        spark_h = 150
        self._draw_rect(pad, y, cw, spark_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, spark_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "RMSD TRACE", lbl_col, max_chars=16)
        n_frames = len(rmsd_vals)
        self._text(pad + cw - 92, y + 16, f"frame {cursor + 1}/{max(1, n_frames)}", (0.42, 0.52, 0.66, 1.0), max_chars=16)
        gx, gy, gw, gh = pad + 10, y + 24, cw - 20, spark_h - 32
        ymax = max(8.0, max(rmsd_vals) if rmsd_vals else 8.0)
        self._sparkline(gx, gy, gw, gh, rmsd_vals, 0.0, ymax, (0.20, 0.82, 0.95, 0.95), cursor=cursor)

        # Field structure vs noise (replaces the peak-h bar).
        y += spark_h + 10
        fld_h = 250
        self._draw_rect(pad, y, cw, fld_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, fld_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 18, "FIELD STRUCTURE", lbl_col, max_chars=18)
        snr_col = (0.30, 0.92, 0.60, 1.0) if snr > 0.0 else (0.95, 0.55, 0.40, 1.0)
        self._text(pad + cw - 78, y + 18, f"{snr:+.1f} dB", snr_col, max_chars=10)
        self._text(pad + 10, y + 38, f"align {align:+.2f}", val_col, max_chars=14)
        self._text(col2, y + 38, f"ac1 {ac:+.2f}", val_col, max_chars=14)
        bx, by, bw, bh = pad + 10, y + 50, cw - 20, 12
        self._draw_rect(bx, by, bw, bh, (0.55, 0.22, 0.28, 1.0))
        self._draw_rect(bx, by, bw * max(0.0, min(1.0, struct_frac)), bh, (0.20, 0.78, 0.86, 1.0))
        self._text(pad + 10, y + 76, "smooth", (0.20, 0.78, 0.86, 1.0), max_chars=8)
        self._text(pad + cw - 52, y + 76, "speckle", (0.85, 0.45, 0.48, 1.0), max_chars=8)
        self._text(pad + 10, y + 96, "ALIGN", lbl_col, max_chars=8)
        self._sparkline(pad + 64, y + 84, cw - 74, 64, align_vals, -1.0, 1.0, (0.95, 0.78, 0.28, 0.95), cursor=cursor)
        self._text(pad + 10, y + 168, "SNR", lbl_col, max_chars=8)
        self._sparkline(pad + 64, y + 156, cw - 74, 64, snr_vals, -20.0, 20.0, (0.30, 0.90, 0.62, 0.95), cursor=cursor)
        self._text(pad + 10, y + 234, "align = corr(h, -dist to dest)    ac1 = neighbor correlation", (0.42, 0.52, 0.66, 1.0), max_chars=58)

        # Legend card with colored swatches
        y += fld_h + 8
        leg_h = 112
        self._draw_rect(pad, y, cw, leg_h, (0.08, 0.105, 0.155, 1.0))
        self._draw_border(pad, y, cw, leg_h, (0.16, 0.22, 0.32, 1.0))
        self._text(pad + 10, y + 16, "LEGEND", lbl_col, max_chars=14)
        legend_items = [
            ((0.98, 0.78, 0.18, 1.0), "Cargo"),
            ((0.35, 0.92, 0.96, 1.0), "Source"),
            ((0.98, 0.35, 0.78, 1.0), "Dest"),
            ((0.96, 0.40, 0.36, 1.0), "Field h > 0"),
            ((0.42, 0.52, 0.98, 1.0), "Field h < 0"),
            ((1.0, 0.86, 0.20, 1.0), "Disturbance"),
            ((0.15, 0.95, 0.55, 1.0), "Gradient"),
        ]
        for idx, (col, name) in enumerate(legend_items):
            row_y = y + 22 + idx * 12
            self._draw_rect(pad + 12, row_y, 9, 9, col)
            self._text(pad + 28, row_y + 9, name, (0.82, 0.87, 0.94, 1.0), max_chars=26)

        self._render_train_panel(window_width, window_height)
        if self.watching and self._watch_label:
            lx = self.left_margin + 8
            ly = self.top_margin + 4
            self._draw_rect(lx, ly, 8 * len(self._watch_label) + 16, 18, (0.05, 0.065, 0.095, 0.82))
            self._text(lx + 8, ly + 13, self._watch_label, (0.92, 0.96, 1.0, 1.0), max_chars=32)
        cargo_n = 0
        if simulation_data and simulation_data.get("cargo") is not None:
            cargo_n = int((simulation_data["cargo"] > 0.5).sum().item())
        self._render_transport(cargo_n)

        # Controls footer
        y += leg_h + 14
        if y + 56 <= window_height:
            self._text(pad + 4, y + 10, "Q  Field     D  Disturbance", (0.48, 0.56, 0.68, 1.0), max_chars=32)
            self._text(pad + 4, y + 25, "G  Gradient    +/- cargo", (0.48, 0.56, 0.68, 1.0), max_chars=32)
            self._text(pad + 4, y + 40, "R  Reset     ESC Quit", (0.48, 0.56, 0.68, 1.0), max_chars=32)

        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glPopMatrix()
        glPopAttrib()

    def render(self, terrain, topology, cargo, hidden_channels=None, source_mask=None, dest_mask=None):
        """RGBA: dim lattice, yellow cargo, cyan source, magenta dest; optional hidden tint."""
        image = torch.zeros((4, self.world_size, self.world_size), device=device, dtype=torch.float32)
        # Dim background for live lattice
        image[0] = 0.08 * topology
        image[1] = 0.08 * topology
        image[2] = 0.10 * topology
        image[3] = 1.0

        # Source and dest stay a dark cell. Rings are drawn on top in the viewer.
        landmark = torch.zeros((self.world_size, self.world_size), dtype=torch.bool, device=device)
        if source_mask is not None:
            landmark = landmark | (source_mask > 0.5)
        if dest_mask is not None:
            landmark = landmark | (dest_mask > 0.5)
        if bool(landmark.any().item()):
            for channel, value in enumerate((0.035, 0.04, 0.055)):
                image[channel] = torch.where(landmark, torch.full_like(image[channel], value), image[channel])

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

        open_cell = torch.ones((self.world_size, self.world_size), dtype=torch.bool, device=device)
        if cargo is not None:
            open_cell = open_cell & (cargo <= 0.5)
        if source_mask is not None:
            open_cell = open_cell & (source_mask <= 0.5)
        if dest_mask is not None:
            open_cell = open_cell & (dest_mask <= 0.5)

        if self.gradient_view_enabled and hidden_channels is not None and HIDDEN_CHANNELS >= 1:
            h = hidden_channels[0]
            padded = torch.nn.functional.pad(h, (1, 1, 1, 1))
            gx = (padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5
            gy = (padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5
            sloped = open_cell & ((gx * gx + gy * gy) > 1e-8)
            self._tint_cells(image, sloped, (0.15, 0.95, 0.55), 0.40)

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
        if mask is None or not bool(mask.any().item()):
            return
        keep = 1.0 - float(alpha)
        for channel, value in enumerate(rgb):
            mixed = (image[channel] * keep + float(value) * float(alpha)).clamp(0.0, 1.0)
            image[channel] = torch.where(mask, mixed, image[channel])

    def _setup_opengl(self):
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

    def update_texture(self, image_tensor):
        if not self.opengl_initialized:
            return
        from .config import DEVICE_TYPE
        if image_tensor.device.type != 'cuda' and image_tensor.device.type != DEVICE_TYPE:
            image_tensor = image_tensor.to(device)
        if PIXEL_SCALE_FACTOR > 1:
            image_tensor = image_tensor.repeat_interleave(PIXEL_SCALE_FACTOR, dim=1).repeat_interleave(PIXEL_SCALE_FACTOR, dim=2)
        image_np = (image_tensor.clamp(0, 1) * PIXEL_SCALE).permute(1, 2, 0).byte().cpu().numpy()
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.render_size, self.render_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, image_np)

    def _render_gradient_arrows(self, simulation_data):
        """Arrows along ∇h, pointing uphill. Length and brightness follow the slope."""
        if not self.gradient_view_enabled or not simulation_data:
            return
        hc = simulation_data.get("hidden_channels")
        if hc is None or hc.numel() == 0:
            return
        h = hc[0].detach()
        height, width = int(h.shape[0]), int(h.shape[1])
        if height < 2 or width < 2:
            return
        padded = torch.nn.functional.pad(h, (1, 1, 1, 1))
        gx = ((padded[1:-1, 2:] - padded[1:-1, :-2]) * 0.5).cpu().numpy()
        gy = ((padded[2:, 1:-1] - padded[:-2, 1:-1]) * 0.5).cpu().numpy()
        cell = 2.0 / float(width)
        reach = 0.42 * cell
        glDisable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glLineWidth(1.5)
        glBegin(GL_LINES)
        for y in range(height):
            for x in range(width):
                dx = float(gx[y, x])
                dy = float(gy[y, x])
                mag = (dx * dx + dy * dy) ** 0.5
                if mag < 0.008:
                    continue
                amp = min(1.0, mag / 0.08)
                inv = 1.0 / mag
                ux, uy = dx * inv, dy * inv
                length = reach * (0.28 + 0.72 * amp)
                cx = (x + 0.5) / width * 2.0 - 1.0
                cy = (y + 0.5) / height * 2.0 - 1.0
                x0, y0 = cx - ux * length * 0.25, cy - uy * length * 0.25
                x1, y1 = cx + ux * length, cy + uy * length
                glColor4f(0.55, 1.0, 0.72, 0.35 + 0.55 * amp)
                glVertex2f(x0, y0)
                glVertex2f(x1, y1)
                head = length * 0.38
                wing = length * 0.32
                bx, by = x1 - ux * head, y1 - uy * head
                glVertex2f(x1, y1)
                glVertex2f(bx - uy * wing, by + ux * wing)
                glVertex2f(x1, y1)
                glVertex2f(bx + uy * wing, by - ux * wing)
        glEnd()
        glLineWidth(1.0)
        glColor4f(1.0, 1.0, 1.0, 1.0)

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
        """Square outline around each source and dest. The cell interior stays dark."""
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
        self._render_markers(simulation_data)
        self.render_debug_info(simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger)
        glutSwapBuffers()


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
        from .es_hyperneat import gene_code_of_file
        gene = gene_code_of_file(dest)
    elif src and src.endswith(".pkl"):
        shutil.copy2(src, dest[:-3] + ".pkl")
        dest = dest[:-3] + ".pkl"
        from .es_hyperneat import gene_code_of_file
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


def load_cnn_checkpoint(path):
    """Load ES-HyperNEAT genome, RL/HyperNEAT state_dict, or GA CPPN genome."""
    if str(path).endswith(".pkl"):
        from .es_hyperneat import load_es_policy
        return load_es_policy(path, device)
    cnn = CargoCNN(device)
    # HyperNEAT .pt may embed a NEAT genome → must allow full unpickle.
    try:
        state_dict = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        state_dict = torch.load(path, map_location=device)
    if isinstance(state_dict, dict) and state_dict.get("_es_hyperneat"):
        from .es_hyperneat import CargoESPolicy
        policy = CargoESPolicy(device)
        policy.load_state_dict(state_dict)
        return policy
    has_conv = any(
        isinstance(k, str) and (k.startswith("conv1.weight") or k.startswith("conv2.weight"))
        for k in state_dict
    )
    if has_conv:
        # Drop non-tensor extras (genome, fitness flags) before load_state_dict.
        tensor_state = {
            k: v for k, v in state_dict.items()
            if torch.is_tensor(v) and (k.startswith("conv1.") or k.startswith("conv2.") or k.startswith("cppn."))
        }
        cnn.load_state_dict(tensor_state, strict=False)
        return cnn
    # Genome-only / CPPN state
    tensor_state = {k: v for k, v in state_dict.items() if torch.is_tensor(v)}
    cnn.load_genome(tensor_state if tensor_state else state_dict)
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


def write_job_status(update, path=None):
    """Merge a training-job snapshot for the viewer. No-op outside a TRAIN job."""
    path = path or os.environ.get("CARGO_JOB_STATUS")
    if not path:
        return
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
        from .es_hyperneat import ES_VERSION, es_params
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


def train_map_specs():
    """East/west dest pairs used when a training job is started from the viewer."""
    world = int(TRAIN_WORLD_SIZE)
    near = float(_default_train_orbit_radius(world))
    center = int(round((WORLD_SIZE // 2) * (world - 1) / max(1, WORLD_SIZE - 1)))
    far = float(max(near + 1.0, min(center - 2, world / 2 - 2)))
    return (
        {"id": "near", "name": "East / West", "pads": (0, 2), "radius": near},
        {"id": "far", "name": "East / West far", "pads": (0, 2), "radius": far},
        {"id": "far4", "name": "Four dests far", "pads": (0, 1, 2, 3), "radius": far},
    )


def train_map_by_id(map_id):
    for spec in train_map_specs():
        if spec["id"] == map_id:
            return spec
    return None


def _current_train_map():
    return train_map_by_id(os.environ.get("CARGO_TRAIN_MAP"))


def place_viewer_map(om, map_id):
    """Place the viewer's dests. Does not change a running training job."""
    spec = train_map_by_id(map_id) or train_map_specs()[0]
    om.orbit_radius = float(spec["radius"])
    om.viewer_pads = tuple(int(p) for p in spec["pads"])
    om.begin_episode(pad_index=random.choice(om.viewer_pads))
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
    parser.add_argument('--train', action='store_true', help='Run GA CNN training (no OpenGL)')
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

    if args.train:
        if not args.model and not args.load:
            clear_saved_networks()
        use_graph = (not TRAIN_HEADLESS) or args.graph
        if TRAIN_HEADLESS and not args.graph:
            print('Headless training mode (no matplotlib graphs)')
        grapher = Grapher() if use_graph else None
        start_cnn_evolution(grapher, load_latest=args.load, seed_path=args.model)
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
    # Viewer episode starts on a random one of the two dests (E or W).
    simulation.organism_manager.begin_episode(pad_index=random.choice(list(_fitness_pad_indices())))
    model_label = "random CNN"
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
            print("Using loaded model in simulation")
        else:
            print("WARNING: --load failed; viewer is running a random CNN")

    renderer = Renderer(VIEWER_WORLD_SIZE)
    renderer.model_label = model_label
    if args.model and os.path.isfile(args.model):
        from .es_hyperneat import gene_code_of_file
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
        elif key == b'd':
            current_renderer.toggle_disturbance_view()
        elif key == b'g':
            current_renderer.toggle_gradient_view()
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
            cell = current_renderer._dest_cell
            current_renderer._dest_cell = None
            restart = current_renderer._restart
            current_renderer._restart = False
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
                stopped = 0
                for job in current_renderer._train_jobs:
                    proc = job.get("proc")
                    if proc is None or proc.poll() is not None:
                        continue
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        proc.terminate()
                    write_job_status({"status": "stopped", "notes": "stopped"}, path=job.get("status"))
                    stopped += 1
                if stopped:
                    print(f"Stopped {stopped} training job{'s' if stopped != 1 else ''}")
                current_renderer._train_panel_t = 0.0
                rendering_frame_counter = rendering_frequency
                step = 0
            if current_renderer._train_request:
                current_renderer._train_request = False
                path = current_renderer._playing_path
                if not path or not os.path.isfile(path):
                    print("No checkpoint to train from")
                else:
                    current_renderer._map_menu = True
                    current_renderer._map_menu_path = path
                    current_renderer.library_open = False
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
            else:
                current_renderer.click_library(x, y) or current_renderer.click_range(x, y) or current_renderer.click_transport(x, y) or current_renderer.click_train(x, y)
            glut.glutPostRedisplay()
        else:
            current_renderer._scrubbing = False

    def motion(x, y):
        if current_renderer._scrubbing and current_renderer.scrub_at(x):
            glut.glutPostRedisplay()

    current_renderer.on_play = on_play
    glut.glutDisplayFunc(display)
    glut.glutKeyboardFunc(keyboard)
    glut.glutSpecialFunc(special)
    glut.glutMouseFunc(mouse)
    glut.glutMotionFunc(motion)
    glut.glutIdleFunc(idle)
    try:
        glut.glutMainLoop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    finally:
        print("Simulation ended")


if __name__ == "__main__":
    main()
