"""Cargo-lattice experiment: full live grid, binary cargo routing, no energy/growth."""
import numpy as np
import torch
import time
import uuid
import random
import os
import glob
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
    """Oriented CNN: cargo / source / dest / hidden → 8 send logits + 1 hidden logit."""
    # E, SE, S, SW, W, NW, N, NE in 3×3 (ci, cj)
    _RING_CIJ = [(1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]
    _RING_DYDX = [(ci - 1, cj - 1) for ci, cj in _RING_CIJ]

    IN_CHANNELS = 3 + HIDDEN_CHANNELS  # cargo, source, dest, hidden...
    OUT_CHANNELS = 8 + HIDDEN_CHANNELS  # 8 send + hidden

    HEAD_CONV1_BIAS = 0
    CONV1_IN_HEADS = list(range(1, 1 + IN_CHANNELS))
    HEAD_SEND = 1 + IN_CHANNELS
    HEAD_HIDDEN0 = HEAD_SEND + 1
    CPPN_HEADS = HEAD_HIDDEN0 + HIDDEN_CHANNELS
    CONV2_HEADS = [HEAD_SEND] * 8 + list(range(HEAD_HIDDEN0, HEAD_HIDDEN0 + HIDDEN_CHANNELS))
    CONV2_OUT_XY = [(cj - 1.0, ci - 1.0) for ci, cj in _RING_CIJ] + [(0.0, 0.0)] * HIDDEN_CHANNELS
    CONV2_OUT_IDS = [0] * 8 + list(range(1, 1 + HIDDEN_CHANNELS))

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
        self.cppn.load_state_dict(cppn_state)
        self.cppn.quantize_parameters()
        self.regenerate_from_cppn()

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

    def forward(self, cargo, source_mask, dest_mask, hidden_channels, rotation_matrix):
        signed_hidden = 2 * hidden_channels - 1
        dest_in = dest_mask * float(DEST_INPUT_GAIN)
        input_channels = torch.cat([
            cargo.unsqueeze(0),
            source_mask.unsqueeze(0),
            dest_in.unsqueeze(0),
            signed_hidden,
        ], dim=0)
        x = oriented_conv.conv1_forward(
            input_channels, self.conv1.weight, self.conv1.bias, rotation_matrix, self._bucket_offsets,
        )
        x = self._activate(x)
        x = self.conv2(x.unsqueeze(0)).squeeze(0)
        send_logits = self._rotate_ring_8way(x[:8], rotation_matrix)
        hidden_logits = x[8:self.OUT_CHANNELS]
        return send_logits, hidden_logits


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


def _pad_fitness(deps, leg_progresses, mean_rmsd, close_sum=0.0):
    """DEPOSIT*deps + PROGRESS*sum(leg_progress) + CLOSE*ΣΔcloseness − RMSD_EPS*meanRMSD."""
    prog_sum = sum(leg_progresses) if leg_progresses else 0.0
    return (
        float(CNN_FITNESS_DEPOSIT_COEF) * float(deps)
        + float(CNN_FITNESS_PROGRESS_COEF) * prog_sum
        + float(CNN_FITNESS_CLOSE_COEF) * float(close_sum)
        - float(CNN_FITNESS_RMSD_EPS) * float(mean_rmsd)
    )


def _aggregate_pad_scores(pad_scores):
    """Combine per-pad scores. Default min so weak starts gate the elite."""
    if not pad_scores:
        return 0.0
    agg = str(CNN_FITNESS_PAD_AGG).lower()
    if agg == "mean":
        return sum(pad_scores) / len(pad_scores)
    return min(pad_scores)


def _leg_progress_fraction(leg_start_rmsd, leg_min_rmsd):
    """Fraction of spawn→dest RMSD closed on one cargo life; ∈ [0, 1]."""
    if leg_start_rmsd is None:
        return 0.0
    start = float(leg_start_rmsd)
    if start <= 1e-6:
        return 0.0
    return max(0.0, (start - float(leg_min_rmsd)) / start)


def _evaluate_cnn_worker(args):
    """Evaluate: min_pad(DEPOSIT*deps + PROGRESS*sum(leg_progress) + CLOSE*ΣΔclose − EPS*RMSD)."""
    cnn_state_dict = args[0]
    world_size = args[1]
    max_time = args[2]
    collect_tick_data = args[4]
    layout_seeds = args[5] if len(args) > 5 else None

    global _worker_device
    cnn = CargoCNN(_worker_device)
    cnn.load_state_dict(cnn_state_dict)

    seeds = list(layout_seeds) if layout_seeds else [None]
    layout_scores = []
    layout_deps = []
    layout_rmsds = []
    tick_data = []
    n_pads = max(1, int(DEST_ORBIT_PERIOD)) if CNN_FITNESS_ALL_PADS else 1
    for seed in seeds:
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        pad_scores = []
        pad_deps = []
        pad_rmsds = []
        for pad in range(n_pads):
            # Fresh world per pad start (cleared hidden); dest still advances 90° on deposit.
            sim = Simulation(enable_debug=False, world_size=world_size)
            om = sim.organism_manager
            om.cargo_cnn = cnn
            _set_orbit_pad(om, pad)
            rmsd_sum = 0.0
            close_sum = 0.0
            prev_rmsd = None
            leg_progresses = []
            leg_start_rmsd = None
            leg_min_rmsd = None
            deps_prev = 0
            data = None
            for t in range(max_time):
                data = sim.update_simulation()
                rmsd = float(data['rmsd'])
                rmsd_sum += rmsd
                deps_now = int(om.deposits)
                has_cargo = float(om.cargo.sum().item()) > 0.5
                if deps_now > deps_prev:
                    # Deposit tick: cargo already respawned; rmsd is next-leg start.
                    # Do not count respawn jump as closeness.
                    for _ in range(deps_now - deps_prev):
                        leg_progresses.append(1.0)
                    leg_start_rmsd = rmsd if has_cargo else None
                    leg_min_rmsd = leg_start_rmsd
                    deps_prev = deps_now
                elif has_cargo:
                    if leg_start_rmsd is None:
                        leg_start_rmsd = rmsd
                        leg_min_rmsd = rmsd
                    elif rmsd < leg_min_rmsd:
                        # Only credit new best distance this leg (no oscillate farming).
                        close_sum += leg_min_rmsd - rmsd
                        leg_min_rmsd = rmsd
                else:
                    leg_start_rmsd = None
                    leg_min_rmsd = None
                if collect_tick_data and pad == 0 and t % 10 == 0:
                    n_cargo = float(om.cargo.sum().item())
                    tick_data.append((t, rmsd, n_cargo, float(deps_now), 0.0, n_cargo))
            if leg_start_rmsd is not None:
                leg_progresses.append(
                    _leg_progress_fraction(leg_start_rmsd, leg_min_rmsd)
                )
            mean_rmsd = rmsd_sum / max_time
            deps = int(om.deposits)
            pad_scores.append(_pad_fitness(deps, leg_progresses, mean_rmsd, close_sum))
            pad_deps.append(deps)
            pad_rmsds.append(mean_rmsd)
            del sim
        layout_scores.append(_aggregate_pad_scores(pad_scores))
        # Log mean deps/RMSD across pads (fitness itself is min-gated).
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
        self._ensure_pool()
        collect_tick_data = self.grapher is not None
        n_layouts = max(1, int(CNN_FITNESS_LAYOUTS))
        layout_seeds = [int(CNN_FITNESS_LAYOUT_SEED) + i for i in range(n_layouts)]
        if not getattr(self, "_printed_layout_seeds", False):
            print(f"Fixed layout seed(s) for all gens: {layout_seeds}")
            self._printed_layout_seeds = True

        args_list = []
        for i in range(pop_size):
            cpu_state = {k: v.cpu().clone() for k, v in subjects[i].state_dict().items()}
            args_list.append((
                cpu_state, self.world_size, self.max_time, i, collect_tick_data, layout_seeds,
            ))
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
        print(f"\nStarting CNN Evolution - {self.epochs} generations")
        print(f"Population size: {CNN_POPULATION_SIZE}")
        pads = max(1, int(DEST_ORBIT_PERIOD)) if CNN_FITNESS_ALL_PADS else 1
        print(f"Eval: world={self.world_size} ticks≤{self.max_time} "
              f"layouts={CNN_FITNESS_LAYOUTS} pads={pads} "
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

    def update_orbit_dest(self, advance=False):
        """Place dest on the circle around source; optionally step the angle."""
        sx, sy = self.source_xy
        x = sx + self.orbit_radius * math.cos(self.orbit_angle)
        y = sy + self.orbit_radius * math.sin(self.orbit_angle)
        self._set_dest(int(round(x)), int(round(y)))
        if advance:
            self.orbit_angle += self.orbit_omega

    def auto_drop(self):
        """Clear cargo on dest, count a deposit, and advance dest one orbit step."""
        dy, dx = self.dest_xy[1], self.dest_xy[0]
        if self.cargo[dy, dx] > 0.5:
            self.cargo[dy, dx] = 0.0
            self.receive_dir[dy, dx] = -1
            self.deposits += 1
            # Multi-pad GA eval freezes the pad so one rollout scores one dest only.
            if getattr(self, "freeze_orbit", False):
                return
            # Move dest only on delivery (next pad along the orbit)
            self.orbit_angle += self.orbit_omega
            self.update_orbit_dest(advance=False)

    def auto_pick(self):
        """Spawn cargo at source whenever the world has no cargo (initial + after deposit)."""
        if self.cargo.sum() > 0.5:
            return
        sy, sx = self.source_xy[1], self.source_xy[0]
        self.cargo[sy, sx] = 1.0
        self.receive_dir[sy, sx] = -1  # spawned → face 0

    def cargo_rmsd(self):
        """Euclidean RMSD of cargo cells to dest on a torus. 0 if no cargos."""
        ys, xs = torch.where(self.cargo > 0.5)
        if ys.numel() == 0:
            return 0.0
        dx = (xs.float() - float(self.dest_xy[0])).abs()
        dy = (ys.float() - float(self.dest_xy[1])).abs()
        dx = torch.minimum(dx, self.world_size - dx)
        dy = torch.minimum(dy, self.world_size - dy)
        return torch.sqrt((dx * dx + dy * dy).mean()).item()

    def apply_handoff_dirs(self, dirs):
        """Move cargo along per-cell direction indices (H,W); resolve conflicts."""
        H = self.world_size
        occupied = self.cargo > 0.5
        if not occupied.any():
            return

        new_cargo = self.cargo.clone()
        claim_dir = torch.full((H, H), 99, dtype=torch.long, device=device)
        claim_sy = torch.full((H, H), -1, dtype=torch.long, device=device)
        claim_sx = torch.full((H, H), -1, dtype=torch.long, device=device)

        ys, xs = torch.where(occupied)
        for i in range(ys.numel()):
            y = int(ys[i].item())
            x = int(xs[i].item())
            d = int(dirs[y, x].item())
            dy, dx = CargoCNN._RING_DYDX[d]
            # No toroidal wrap for cargo: always-east was "solving" west pads via
            # a full-world circuit (false multi-pad progress). Walls force dest use.
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= H or nx < 0 or nx >= H:
                continue
            if occupied[ny, nx]:
                continue
            if d < int(claim_dir[ny, nx].item()):
                claim_dir[ny, nx] = d
                claim_sy[ny, nx] = y
                claim_sx[ny, nx] = x

        new_receive = self.receive_dir.clone()
        tys, txs = torch.where(claim_sy >= 0)
        for i in range(tys.numel()):
            ty = int(tys[i].item())
            tx = int(txs[i].item())
            sy = int(claim_sy[ty, tx].item())
            sx = int(claim_sx[ty, tx].item())
            send_d = int(claim_dir[ty, tx].item())
            new_cargo[sy, sx] = 0.0
            new_cargo[ty, tx] = 1.0
            new_receive[sy, sx] = -1
            # Arrived from opposite of sender's send dir
            new_receive[ty, tx] = (send_d + 4) % 8

        self.cargo = new_cargo.clamp(0, 1)
        self.receive_dir = new_receive

    def apply_handoff(self, send_logits):
        """Move cargo along argmax send direction (eval / GA path)."""
        self.apply_handoff_dirs(send_logits.argmax(dim=0))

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

    def step(self):
        """One cargo tick. Returns rmsd after the step (episode fitness computed in worker)."""
        self.auto_pick()
        self.update_cell_rotations()
        with torch.no_grad():
            send_logits, hidden_logits = self.cargo_cnn(
                self.cargo, self.source_mask, self.dest_mask, self.hidden_channels, self.rotation_matrix,
            )
        self.hidden_channels = (hidden_logits > 0).float()
        self.apply_handoff(send_logits)
        # Drop on the landing tick (same timing as step_rl reward credit)
        self.auto_drop()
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
        self.left_margin = 300
        self.top_margin = 50
        self.bottom_margin = 50
        self.right_margin = 50
        self.debug_text_enabled = True
        self.hidden_view_enabled = True
        self.last_image = None

    def toggle_hidden_view(self):
        self.hidden_view_enabled = not self.hidden_view_enabled
        print(f"Hidden channel colors: {'ON' if self.hidden_view_enabled else 'OFF'}")

    def toggle_debug_text(self):
        self.debug_text_enabled = not self.debug_text_enabled

    def render_text(self, x, y, text):
        try:
            glRasterPos2f(x, y)
            for char in text:
                glut.glutBitmapCharacter(glut.GLUT_BITMAP_8_BY_13, ord(char))
        except Exception as e:
            print(f"Text rendering error: {e}")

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
        glColor4f(0.0, 1.0, 0.0, 1.0)
        fps = logger.get_fps() if logger else 0.0
        n_cargo = float(simulation_data['cargo'].sum().item()) if simulation_data else 0
        rmsd = float(simulation_data.get('rmsd', 0.0)) if simulation_data else 0
        deps = int(simulation_data.get('deposits', 0)) if simulation_data else 0
        lines = [
            f"FPS: {fps:.1f}",
            f"Cargo cells: {n_cargo:.0f}",
            f"Deposits: {deps}",
            f"RMSD: {rmsd:.3f}",
            f"Hidden (q): {'ON' if self.hidden_view_enabled else 'OFF'}",
            "Source=cyan center  Dest=magenta orbit  Cargo=yellow",
        ]
        for i, line in enumerate(lines):
            self.render_text(10, 20 + i * 15, line)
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

        if source_mask is not None:
            image[0] = torch.where(source_mask > 0.5, torch.zeros_like(image[0]), image[0])
            image[1] = torch.where(source_mask > 0.5, torch.ones_like(image[1]) * 0.85, image[1])
            image[2] = torch.where(source_mask > 0.5, torch.ones_like(image[2]), image[2])
        if dest_mask is not None:
            image[0] = torch.where(dest_mask > 0.5, torch.ones_like(image[0]), image[0])
            image[1] = torch.where(dest_mask > 0.5, torch.zeros_like(image[1]), image[1])
            image[2] = torch.where(dest_mask > 0.5, torch.ones_like(image[2]) * 0.85, image[2])

        if cargo is not None:
            c = cargo > 0.5
            image[0] = torch.where(c, torch.ones_like(image[0]), image[0])
            image[1] = torch.where(c, torch.ones_like(image[1]), image[1])
            image[2] = torch.where(c, torch.zeros_like(image[2]), image[2])

        if hidden_channels is not None and self.hidden_view_enabled and HIDDEN_CHANNELS >= 1:
            # Tint cells with hidden on toward red without erasing cargo yellow entirely
            h = hidden_channels[0] > 0.5
            image[0] = torch.where(h & ~(cargo > 0.5), torch.clamp(image[0] + 0.4, 0, 1), image[0])

        return image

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
        from config import DEVICE_TYPE
        if image_tensor.device.type != 'cuda' and image_tensor.device.type != DEVICE_TYPE:
            image_tensor = image_tensor.to(device)
        if PIXEL_SCALE_FACTOR > 1:
            image_tensor = image_tensor.repeat_interleave(PIXEL_SCALE_FACTOR, dim=1).repeat_interleave(PIXEL_SCALE_FACTOR, dim=2)
        image_np = (image_tensor.clamp(0, 1) * PIXEL_SCALE).permute(1, 2, 0).byte().cpu().numpy()
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.render_size, self.render_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, image_np)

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
        self.render_debug_info(simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger)
        glutSwapBuffers()


def clear_saved_networks():
    files = glob.glob('data/cnn_*.pt') + glob.glob('data/cnn_rl_*.pt')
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


def load_cnn_checkpoint(path):
    """Load RL full state_dict, or GA CPPN genome (regenerate kernels)."""
    cnn = CargoCNN(device)
    state_dict = torch.load(path, map_location=device)
    has_conv = any(k.startswith('conv1.weight') or k.startswith('conv2.weight') for k in state_dict)
    # RL checkpoints and full saves include conv weights — load them as-is.
    if has_conv:
        cnn.load_state_dict(state_dict, strict=False)
        return cnn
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
            files = glob.glob('data/cnn_*_gen*_*.pt') + glob.glob('data/cnn_rl_*_ep*_*.pt')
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


def start_cnn_evolution(grapher: Grapher | None = None, load_latest=False):
    print("Starting CNN Evolution Training (cargo lattice)...")
    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method('spawn', force=True)
    print(f"Train world={TRAIN_WORLD_SIZE} max_time={CNN_TRAINING_MAX_TIME} "
          f"layouts={CNN_FITNESS_LAYOUTS} pop={CNN_POPULATION_SIZE}")
    print(f"Source=center {CARGO_SOURCE}  orbit_radius={DEST_ORBIT_RADIUS} "
          f"steps/rev={DEST_ORBIT_PERIOD} (scaled on train world)")
    pads = max(1, int(DEST_ORBIT_PERIOD)) if CNN_FITNESS_ALL_PADS else 1
    pad_agg = str(CNN_FITNESS_PAD_AGG).lower()
    print(
        "Episode: dest advances 90° on delivery; respawn on deposit; "
        f"fitness = {pad_agg} over {pads} pad start(s) of "
        f"{CNN_FITNESS_DEPOSIT_COEF:g}*deps + "
        f"{CNN_FITNESS_PROGRESS_COEF:g}*sum(leg_progress) + "
        f"{CNN_FITNESS_CLOSE_COEF:g}*ΣΔcloseness − "
        f"{CNN_FITNESS_RMSD_EPS:g}*meanRMSD "
        f"(fresh hidden each start; orbit rotates)"
    )
    n_genome = sum(p.numel() for p in BasicCPPN(device, n_outputs=CargoCNN.CPPN_HEADS).parameters())
    if CPPN_DISCRETE:
        alphabet = list(CPPN_DISC_VALUES)
        print(f"CPPN genome: discrete ternary {alphabet} · {n_genome} params · "
              f"|S|={len(alphabet)}^{n_genome}")
    else:
        print(f"CPPN genome: continuous · {n_genome} params · mut±{CNN_MUTATION_MAGNITUDE}")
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
    print(f"\nTraining completed! Best CNN parameters:")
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
    args = parser.parse_args()

    if args.train_rl:
        if not args.load:
            clear_saved_networks()
        start_cnn_rl(load_latest=args.load)
        return

    if args.train:
        if not args.load:
            clear_saved_networks()
        use_graph = (not TRAIN_HEADLESS) or args.graph
        if TRAIN_HEADLESS and not args.graph:
            print('Headless training mode (no matplotlib graphs)')
        grapher = Grapher() if use_graph else None
        start_cnn_evolution(grapher, load_latest=args.load)
        return

    glut.glutInit()
    glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB)
    left_margin = 300
    top_margin = 10
    bottom_margin = 10
    right_margin = 10
    render_size = int(WORLD_SIZE * PIXEL_SCALE_FACTOR)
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

    simulation = Simulation()
    if args.load:
        loaded_cnn = load_latest_cnn()
        if loaded_cnn is not None:
            simulation.organism_manager.cargo_cnn = loaded_cnn
            print("Using loaded model in simulation")

    renderer = Renderer(WORLD_SIZE)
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
        if key == 27:
            glut.glutLeaveMainLoop()
        elif key == b'q':
            current_renderer.toggle_hidden_view()
        elif key == b'r':
            print("Reloading simulation...")
            current_simulation = Simulation()
            if main_args.load:
                loaded_cnn = load_latest_cnn()
                if loaded_cnn is not None:
                    current_simulation.organism_manager.cargo_cnn = loaded_cnn
            print("Simulation reloaded")

    def idle():
        nonlocal rendering_frame_counter, last_sim_data, last_frame_time
        global current_simulation, current_renderer
        if replay_mode and hasattr(current_simulation, 'replay_simulation') and current_simulation.replay_simulation is not None:
            last_sim_data = current_simulation.replay_simulation.update_simulation()
        else:
            last_sim_data = current_simulation.update_simulation()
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

    glut.glutDisplayFunc(display)
    glut.glutKeyboardFunc(keyboard)
    glut.glutIdleFunc(idle)
    try:
        glut.glutMainLoop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    finally:
        print("Simulation ended")


if __name__ == "__main__":
    main()
