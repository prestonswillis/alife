import numpy as np
import torch
import time
from noise import pnoise2, pnoise3
from scipy import ndimage
from scipy.ndimage import label as ndimage_label
import csv
import torchvision
import torchvision.transforms as transforms
import OpenGL.GL as gl
import OpenGL.GLUT as glut
from OpenGL.GL import *
from OpenGL.GLUT import *
from OpenGL.arrays import vbo
from OpenGL.GL import glRasterPos2f, glCallLists
import ctypes
import uuid
import random
import os
import glob
import multiprocessing
from functools import partial
import gc

# Import our modules
from config import *
from gpu_handler import GPUHandler
from logger import Logger
from input_handler import InputHandler
from Grapher import Grapher
import argparse
import oriented_conv

# Initialize GPU handler
gpu_handler = GPUHandler()
device = gpu_handler.get_device()

# Runtime: False zeros K_env so cells neither drink nor leak to terrain
env_coupling_enabled = True

# Global best CNN for replay
current_best_cnn = None
replay_mode = False

class BasicCPPN(torch.nn.Module):
    """Compositional Pattern-Producing Network for CNN kernel weights.

    Hidden activations are sin → gaussian (not tanh → tanh) so kernel fields can
    be higher-frequency / more localized — sharp directional taps instead of soft blobs.
    """
    N_INPUTS = 5

    def __init__(self, device, n_outputs=1):
        super().__init__()
        self.device = device
        # Input: (x, y, r, in_ch, out_ch); x/y are cell-local, so kernels can be directional
        self.fc1 = torch.nn.Linear(self.N_INPUTS, 16, device=device)
        self.fc2 = torch.nn.Linear(16, 16, device=device)
        # One output head per output group, sharing the hidden layers
        self.fc3 = torch.nn.Linear(16, n_outputs, device=device)
        self.to(device)

    @staticmethod
    def act1(z):
        """Periodic basis (HyperNEAT-style sin)."""
        return torch.sin(z)

    @staticmethod
    def act2(z):
        """Localized bump: exp(-z²)."""
        return torch.exp(-z.square())

    def forward(self, coords):
        """
        Input: coords of shape (N, 5) where columns are [x, y, r, in_ch, out_ch]
        Output: weights of shape (N, n_outputs)
        """
        x = self.act1(self.fc1(coords))
        x = self.act2(self.fc2(x))
        x = self.fc3(x)
        return x

    def _select_heads(self, out, idx):
        """Pick one CPPN head per coordinate row; idx=None uses head 0."""
        if idx is None:
            return out[:, 0]
        return out.gather(1, idx.unsqueeze(1)).squeeze(1)

    @staticmethod
    def _norm(i, n):
        return (i / (n - 1)) * 2 - 1 if n > 1 else 0.0

    def coord_rows(self, in_channels, out_channels, kernel_size, out_xy=None, out_ids=None):
        """CPPN input rows in (out, in, ky, kx) order.

        out_xy[o] offsets output o's position (for 1x1 outputs that point at a neighbor);
        out_ids[o] replaces o as its channel id, so outputs can share an out_ch value.
        """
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
        """Generate conv weights; heads[o] picks the CPPN head per out channel, or in_heads[i] per in channel"""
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
        """Generate bias values; heads[o] selects the CPPN head for out channel o"""
        coords = self.coord_rows(1, out_channels, 1, out_xy, out_ids)
        idx = None if heads is None else torch.tensor(heads, dtype=torch.long, device=self.device)
        return self._select_heads(self.forward(coords), idx)


class EnergyDistributionCNN(torch.nn.Module):
    """CNN that outputs K_env, 8-direction energy conductances, and next hidden-state logits."""
    # 8 compass directions clockwise from East: E, SE, S, SW, W, NW, N, NE
    _RING_CIJ = [(1, 2), (2, 2), (2, 1), (2, 0), (1, 0), (0, 0), (0, 1), (0, 2)]
    IN_CHANNELS = 2 + HIDDEN_CHANNELS
    OUT_CHANNELS = 9 + HIDDEN_CHANNELS
    # CPPN heads
    #   conv1: one for its bias, one per input channel (energy, terrain, each hidden channel)
    #   conv2: K_env, K_energy (one head shared by all 8 directions), one per hidden channel
    HEAD_CONV1_BIAS = 0
    CONV1_IN_HEADS = list(range(1, 1 + IN_CHANNELS))
    HEAD_K_ENV = 1 + IN_CHANNELS
    HEAD_K_ENERGY = HEAD_K_ENV + 1
    HEAD_HIDDEN0 = HEAD_K_ENERGY + 1
    CPPN_HEADS = HEAD_HIDDEN0 + HIDDEN_CHANNELS
    CONV2_HEADS = [HEAD_K_ENV] + [HEAD_K_ENERGY] * 8 + list(range(HEAD_HIDDEN0, HEAD_HIDDEN0 + HIDDEN_CHANNELS))
    # conv2 CPPN positions: each energy direction sits at the conv1 tap it points at (cell-local frame),
    # and all 8 share one out_ch id so only x/y tells them apart
    CONV2_OUT_XY = [(0.0, 0.0)] + [(cj - 1.0, ci - 1.0) for ci, cj in _RING_CIJ] + [(0.0, 0.0)] * HIDDEN_CHANNELS
    CONV2_OUT_IDS = [0] + [1] * 8 + list(range(2, 2 + HIDDEN_CHANNELS))

    @staticmethod
    def _make_bucket_offsets(device):
        """Per-bucket (8) local-ring (8) dy/dx offsets into the world grid."""
        offsets = torch.zeros(8, 8, 2, dtype=torch.long, device=device)
        for k in range(8):
            for l in range(8):
                ci, cj = EnergyDistributionCNN._RING_CIJ[(l + k) % 8]
                offsets[k, l, 0] = ci - 1
                offsets[k, l, 1] = cj - 1
        return offsets

    def __init__(self, device):
        super().__init__()
        self.device = device
        self.register_buffer(
            '_bucket_offsets',
            self._make_bucket_offsets(device),
            persistent=False,
        )
        # CPPN for generating kernel weights
        self.cppn = BasicCPPN(device, n_outputs=self.CPPN_HEADS)
        
        # Input: energy + terrain + hidden
        # Output: K_env + 8 energy + next hidden state logits
        self.conv1 = torch.nn.Conv2d(self.IN_CHANNELS, 32, kernel_size=3, stride=1, padding=0, device=device)
        self.conv2 = torch.nn.Conv2d(32, self.OUT_CHANNELS, kernel_size=1, device=device)
        
        self.regenerate_from_cppn()
        self.to(device)

    def regenerate_from_cppn(self):
        """Rebuild both conv layers from the CPPN genome."""
        self.conv1.weight.data = self.cppn.generate_conv_weights(self.IN_CHANNELS, 32, 3, in_heads=self.CONV1_IN_HEADS)
        self.conv1.bias.data = self.cppn.generate_bias(32, heads=[self.HEAD_CONV1_BIAS] * 32)
        self._regenerate_conv2_from_cppn()

    def _regenerate_conv2_from_cppn(self):
        conv2_pos = dict(heads=self.CONV2_HEADS, out_xy=self.CONV2_OUT_XY, out_ids=self.CONV2_OUT_IDS)
        self.conv2.weight.data = self.cppn.generate_conv_weights(32, self.OUT_CHANNELS, 1, **conv2_pos)
        self.conv2.bias.data = self.cppn.generate_bias(self.OUT_CHANNELS, **conv2_pos)

    def load_genome(self, state_dict):
        """Load CPPN weights and regenerate convs, so checkpoints from other conv shapes still load."""
        cppn_state = {k[len('cppn.'):]: v for k, v in state_dict.items() if k.startswith('cppn.')}
        self.cppn.load_state_dict(cppn_state)
        self.regenerate_from_cppn()

    def _rotate_ring_8way(self, ring, rotation_matrix, inverse=False):
        """Rotate 8-direction ring between cell-local and world frame."""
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

    def forward(self, energy, terrain, hidden_channels, rotation_matrix, live=None):
        # Perceived hidden state: on = +1, off = -1, empty tile = 0 (live=None treats every tile as a cell)
        signed_hidden = 2 * hidden_channels - 1
        if live is not None:
            signed_hidden = signed_hidden * live.unsqueeze(0)
        input_channels = torch.cat([
            energy.unsqueeze(0),
            terrain.unsqueeze(0),
            signed_hidden,
        ], dim=0)
        
        x = oriented_conv.conv1_forward(
            input_channels,
            self.conv1.weight,
            self.conv1.bias,
            rotation_matrix,
            self._bucket_offsets,
        )
        x = self._activate(x)
        x = self.conv2(x.unsqueeze(0)).squeeze(0)
        
        k = torch.sigmoid(x[:9] - K_OPEN_BIAS) * K_MAX
        k_env = k[0]
        # Cap total outflow conductance at K_MAX (prevents overshoot); one direction can still take all of it
        k_ring = k[1:9]
        total = k_ring.sum(dim=0, keepdim=True)
        k_ring = k_ring * torch.clamp(K_MAX / total.clamp(min=1e-12), max=1.0)
        k_energy = self._rotate_ring_8way(k_ring, rotation_matrix)
        hidden_logits = x[9:self.OUT_CHANNELS]
        return k_env, k_energy, hidden_logits


class CNNGeneticAlgorithm:
    """Genetic algorithm for training CNN weights with GPU evaluation"""
    def __init__(self, pop_size, mut_rate, mut_mag, device):
        self.pop_size = pop_size
        self.mut_rate = mut_rate
        self.mut_mag = mut_mag
        self.device = device
        self.fittest_index = 0
        self.run_id = str(uuid.uuid1())[:4]
        
        # Initialize population of CNNs
        self.subjects = [EnergyDistributionCNN(device) for _ in range(pop_size)]
        self.fitness_scores = [0.0] * pop_size
        
    def reset_fitness(self):
        """Reset all fitness scores"""
        self.fitness_scores = [0.0] * self.pop_size
        
    def compute_generation(self):
        """Run one generation of evolution"""
        self.calc_fittest()
        
        # Save best model if fitness > 0
        # if self.fitness_scores[self.fittest_index] > 0:
        #     self.save_model(self.fittest_index)
            
        # Crossover and mutation
        self.crossover(self.subjects[self.fittest_index])
        self.mutate()
        
    def calc_fittest(self):
        """Find the fittest individual"""
        best_fitness = 0
        best_index = 0
        for i, fitness in enumerate(self.fitness_scores):
            if fitness > best_fitness:
                best_fitness = fitness
                best_index = i
        self.fittest_index = best_index
        
    def crossover(self, parent):
        """Copy parent CPPN weights to all subjects and regenerate CNN kernels"""
        for i in range(self.pop_size):
            if i != self.fittest_index:  # Don't overwrite the parent
                # Copy CPPN parameters
                self.subjects[i].cppn.fc1.weight.data = parent.cppn.fc1.weight.data.clone()
                self.subjects[i].cppn.fc1.bias.data = parent.cppn.fc1.bias.data.clone()
                self.subjects[i].cppn.fc2.weight.data = parent.cppn.fc2.weight.data.clone()
                self.subjects[i].cppn.fc2.bias.data = parent.cppn.fc2.bias.data.clone()
                self.subjects[i].cppn.fc3.weight.data = parent.cppn.fc3.weight.data.clone()
                self.subjects[i].cppn.fc3.bias.data = parent.cppn.fc3.bias.data.clone()
                
                self.subjects[i].regenerate_from_cppn()
                
    def mutate(self):
        """Apply mutations to all subjects except the fittest"""
        for i in range(self.pop_size):
            if i == self.fittest_index:  # Don't mutate the fittest
                continue
            
            # Mutate CPPN parameters
            for layer in [self.subjects[i].cppn.fc1, self.subjects[i].cppn.fc2, self.subjects[i].cppn.fc3]:
                mutation_mask = torch.rand_like(layer.weight) < self.mut_rate
                mutations = (torch.rand_like(layer.weight) - 0.5) * 2 * self.mut_mag
                layer.weight.data[mutation_mask] += mutations[mutation_mask]
                
                mutation_mask = torch.rand_like(layer.bias) < self.mut_rate
                mutations = (torch.rand_like(layer.bias) - 0.5) * 2 * self.mut_mag
                layer.bias.data[mutation_mask] += mutations[mutation_mask]
            
            self.subjects[i].regenerate_from_cppn()
                
    def save_model(self, index, generation=None, train_decay=None, train_repro=None):
        """Save model weights to file"""
        param_tag = ''
        if train_decay is not None and train_repro is not None:
            param_tag = f'_d{train_decay}_r{train_repro}'
        if generation is not None:
            filename = f'data/cnn_{self.run_id}{param_tag}_gen{generation}_{self.fitness_scores[index]:.6f}.pt'
        else:
            filename = f'data/cnn_{self.run_id}{param_tag}_{self.fitness_scores[index]:.6f}.pt'
        # Ensure data directory exists
        os.makedirs('data', exist_ok=True)
        torch.save(self.subjects[index].state_dict(), filename)
        print(f"Saved model: {filename}")
        
    def load_model(self, filename):
        """Load model weights from file"""
        try:
            state_dict = torch.load(filename, map_location=self.device)
            self.subjects[0].load_genome(state_dict)
            print(f"Loaded model: {filename}")
        except Exception as e:
            print(f"Couldn't load {filename}: {e}")
    
    def load_latest_model(self):
        """Load the fittest model from the last generation of the last run"""
        # Find all .pt files in data directory
        pattern = 'data/cnn_*_gen*_*.pt'
        files = glob.glob(pattern)
        
        if not files:
            print("No saved models found in data/ directory")
            return False
        
        # Sort by modification time (newest first)
        files.sort(key=os.path.getmtime, reverse=True)
        
        # Get the most recent file
        latest_file = files[0]
        self.load_model(latest_file)
        return True


# Worker process initialization - set device once per process
_worker_device = None

def _init_worker(device_str):
    """Initialize worker process with device (called once per worker process)"""
    global _worker_device
    from config import DEVICE_TYPE
    if device_str.startswith('cuda'):
        _worker_device = torch.device(device_str)
    elif device_str == DEVICE_TYPE:
        _worker_device = torch.device(device_str)
    else:
        _worker_device = torch.device('cpu')
    
    # Set global device for this worker process (used by Simulation and related classes)
    import sys
    current_module = sys.modules[__name__]
    current_module.device = _worker_device

def _release_device_memory(torch_device):
    gc.collect()
    if torch_device.type == 'mps':
        torch.mps.empty_cache()
    elif torch_device.type == 'cuda':
        torch.cuda.empty_cache()

def _evaluate_cnn_worker(args):
    """Worker function for multiprocessing CNN evaluation.

    args: (state_dict, world_size, max_time, bot_index, collect_tick_data,
           layout_seeds=None, patch_home_clearance=None, patch_max_distance=None)
    Fitness is the mean cell-tick sum over layout_seeds (one unseeded layout if None).
    """
    cnn_state_dict = args[0]
    world_size = args[1]
    max_time = args[2]
    bot_index = args[3]
    collect_tick_data = args[4]
    layout_seeds = args[5] if len(args) > 5 else None
    patch_home_clearance = args[6] if len(args) > 6 else None
    patch_max_distance = args[7] if len(args) > 7 else None

    global _worker_device

    cnn = EnergyDistributionCNN(_worker_device)
    cnn.load_state_dict(cnn_state_dict)

    seeds = list(layout_seeds) if layout_seeds else [None]
    layout_scores = []
    tick_data = []
    for seed in seeds:
        if seed is not None:
            random.seed(seed)
            torch.manual_seed(seed)
        sim = Simulation(
            enable_debug=False,
            world_size=world_size,
            patch_home_clearance=patch_home_clearance,
            patch_max_distance=patch_max_distance,
        )
        sim.organism_manager.energy_distribution_cnn = cnn

        total_cell_count = 0.0
        for t in range(max_time):
            sim.update_simulation()
            current_cell_count = torch.sum(sim.organism_manager.topology_matrix).item()
            total_cell_count += current_cell_count

            if collect_tick_data and t % 10 == 0:
                org_energy = torch.sum(sim.organism_manager.energy_matrix).item()
                env_energy = torch.sum(sim.environment.terrain).item()
                total = org_energy + env_energy
                tick_data.append((t, total_cell_count, current_cell_count, org_energy, env_energy, total))

            if current_cell_count == 0:
                break

        layout_scores.append(total_cell_count)
        del sim

    fitness = sum(layout_scores) / len(layout_scores)
    del cnn
    _release_device_memory(_worker_device)

    return (fitness, tick_data)


class CNNEvaluator:
    """CNN evaluator for GPU-accelerated fitness computation"""
    def __init__(self, world_size, max_time, device):
        self.world_size = world_size
        self.max_time = max_time
        self.device = device
        self.grapher = None
        self.current_generation_max_fitness = 0.0
        self.pool = None
        
    def _ensure_pool(self):
        """Create pool if it doesn't exist"""
        if self.pool is None:
            device_str = str(self.device)
            pool_kwargs = {
                'processes': TRAIN_WORKER_COUNT,
                'initializer': _init_worker,
                'initargs': (device_str,),
            }
            if TRAIN_WORKER_MAX_TASKS is not None:
                pool_kwargs['maxtasksperchild'] = TRAIN_WORKER_MAX_TASKS
            self.pool = multiprocessing.Pool(**pool_kwargs)
    
    def close_pool(self):
        """Close and terminate the multiprocessing pool"""
        if self.pool is not None:
            try:
                self.pool.close()
                self.pool.join(timeout=5)
            except Exception:
                pass
            finally:
                try:
                    self.pool.terminate()
                    self.pool.join()
                except Exception:
                    pass
                self.pool = None
    
    def __del__(self):
        """Ensure pool is cleaned up on deletion"""
        self.close_pool()
        
    def evaluate_population(self, subjects, pop_size):
        """Evaluate entire population using multiprocessing.

        All genomes share the same layout seeds this generation so ranking is fair.
        """
        self._ensure_pool()

        collect_tick_data = self.grapher is not None
        # One fixed seed for the entire training run (and testing); never re-roll per generation.
        n_layouts = max(1, int(CNN_FITNESS_LAYOUTS))
        layout_seeds = [int(CNN_FITNESS_LAYOUT_SEED) + i for i in range(n_layouts)]
        if not getattr(self, "_printed_layout_seeds", False):
            print(f"Fixed layout seed(s) for all gens: {layout_seeds}")
            self._printed_layout_seeds = True

        use_train_patches = self.world_size != WORLD_SIZE
        patch_lo = TRAIN_PATCH_HOME_CLEARANCE if use_train_patches else None
        patch_hi = TRAIN_PATCH_MAX_DISTANCE if use_train_patches else None

        args_list = []
        for i in range(pop_size):
            state_dict = subjects[i].state_dict()
            cpu_state_dict = {k: v.cpu().clone() for k, v in state_dict.items()}
            args_list.append((
                cpu_state_dict, self.world_size, self.max_time, i, collect_tick_data,
                layout_seeds, patch_lo, patch_hi,
            ))

        results = self.pool.map(_evaluate_cnn_worker, args_list)
        
        # Extract fitness scores and process tick data
        fitness_scores = []
        if self.grapher is not None:
            for i, (fitness, tick_data) in enumerate(results):
                fitness_scores.append(fitness)
                # Process tick data for grapher
                for t, total_cell_count, current_cell_count, org_energy, env_energy, total in tick_data:
                    self.grapher.enqueue_tick(t, self.current_generation_max_fitness, [total_cell_count], org_energy, env_energy, total)
                    self.grapher.enqueue_bot_tick(i, t, total_cell_count, current_cell_count, env_energy, total)
                # Process queued updates periodically
                try:
                    self.grapher.process_queued()
                except Exception:
                    pass
        else:
            fitness_scores = [fitness for fitness, _ in results]
        
        # Clean up to free memory
        del args_list
        del results
        _release_device_memory(self.device)
        
        return fitness_scores
    
    def _evaluate_single_cnn(self, simulation, bot_index: int | None = None):
        """Evaluate a single CNN simulation"""
        total_cell_count = 0.0
        
        # Run simulation for max_time steps
        for t in range(self.max_time):
            sim_data = simulation.update_simulation()
            
            # Calculate fitness based on total cell count
            current_cell_count = torch.sum(simulation.organism_manager.topology_matrix).item()
            total_cell_count += current_cell_count

            # Tick graph update every 10 ticks if grapher attached
            if self.grapher is not None and t % 10 == 0:
                org_energy = torch.sum(simulation.organism_manager.energy_matrix).item()
                env_energy = torch.sum(simulation.environment.terrain).item()
                total = org_energy + env_energy
                # enqueue only; GUI update happens in main thread
                # For fitness series, use cumulative fitness (total accumulated cell count so far)
                self.grapher.enqueue_tick(t, self.current_generation_max_fitness, [total_cell_count], org_energy, env_energy, total)
                if bot_index is not None:
                    # For per-bot fitness series, use cumulative fitness
                    # Pass current_cell_count for org_energy parameter so organism graph shows cell count
                    self.grapher.enqueue_bot_tick(bot_index, t, total_cell_count, current_cell_count, env_energy, total)
            
            # Early termination if cell count drops to zero
            if current_cell_count == 0:
                break
                
        # Fitness is total accumulated cell count over time (rewards high cell count sustained longer)
        fitness = total_cell_count
        return fitness


class CNNEvolutionDriver:
    """Evolution driver for CNN training with GPU evaluation and replay"""
    def __init__(self, world_size, epochs=100, max_time=100):
        self.world_size = world_size
        self.epochs = epochs
        self.max_time = max_time
        
        # Genetic algorithm parameters
        self.ga = CNNGeneticAlgorithm(CNN_POPULATION_SIZE, CNN_MUTATION_RATE, CNN_MUTATION_MAGNITUDE, device)
        
        # Evaluator
        self.evaluator = CNNEvaluator(world_size, max_time, device)
        self.grapher = None
        
        # Replay simulation for showing best organism
        self.replay_simulation = None
        
    def evaluate_cnn(self, cnn, simulation):
        """Evaluate a CNN by running simulation and measuring fitness"""
        # Create a copy of simulation with this CNN (debug disabled during training)
        test_sim = Simulation(enable_debug=False)
        test_sim.organism_manager.energy_distribution_cnn = cnn
        
        total_cell_count = 0.0
        
        # Run simulation for max_time steps
        for t in range(self.max_time):
            sim_data = test_sim.update_simulation()
            
            # Calculate fitness based on total cell count
            current_cell_count = torch.sum(test_sim.organism_manager.topology_matrix).item()
            total_cell_count += current_cell_count
            
            # Early termination if cell count drops to zero
            if current_cell_count == 0:
                break
                
        # Fitness is total accumulated cell count over time
        fitness = total_cell_count
        return fitness
    
    def create_replay_simulation(self, best_cnn):
        """Create a simulation for replaying the best organism"""
        global current_best_cnn, replay_mode
        
        # Create new simulation with the best CNN
        self.replay_simulation = Simulation()
        self.replay_simulation.organism_manager.energy_distribution_cnn = best_cnn
        
        # Update global variables
        current_best_cnn = best_cnn
        replay_mode = True
        
        # Store replay simulation in main simulation for access (only if OpenGL sim is running)
        if 'current_simulation' in globals():
            try:
                current_simulation.replay_simulation = self.replay_simulation
            except Exception:
                pass
        
        print(f"Created replay simulation with best CNN (fitness/cell count: {self.ga.fitness_scores[self.ga.fittest_index]:.6f})")
        print("Press 'r' to toggle replay mode and see the best organism in action!")
        
    def run_evolution(self, train_decay=None, train_repro=None):
        """Run the evolution process with multiprocessing GPU evaluation"""
        print(f"\nStarting CNN Evolution - {self.epochs} generations")
        print(f"Population size: {CNN_POPULATION_SIZE}")
        print(f"Eval: world={self.world_size} ticks≤{self.max_time} "
              f"layouts={CNN_FITNESS_LAYOUTS} fixed_seed={CNN_FITNESS_LAYOUT_SEED}")
        print(f"Using {TRAIN_WORKER_COUNT} worker processes (maxtasksperchild={TRAIN_WORKER_MAX_TASKS})")
        
        try:
            for gen in range(self.epochs):
                print(f"\nGeneration {gen + 1}/{self.epochs}")
                
                # Evaluate entire population sequentially
                print("Evaluating population...")
                if self.grapher is not None:
                    self.evaluator.grapher = self.grapher
                fitness_scores = self.evaluator.evaluate_population(
                    self.ga.subjects, 
                    CNN_POPULATION_SIZE
                )
                
                # Update fitness scores
                self.ga.fitness_scores = fitness_scores
                
                # Print individual results
                for i, fitness in enumerate(fitness_scores):
                    print(f"CNN {i}: fitness (cell count) = {fitness:.6f}")
                    
                # Run one generation
                self.ga.compute_generation()
                
                # Print summary
                best_fitness = self.ga.fitness_scores[self.ga.fittest_index]
                print(f"Best fitness (cell count): {best_fitness:.6f}")
                print(f"Best CNN conv1 weight shape: {self.ga.subjects[self.ga.fittest_index].conv1.weight.data.shape}")
                print(f"Best CNN conv2 weight shape: {self.ga.subjects[self.ga.fittest_index].conv2.weight.data.shape}")
                
                # Save the fittest network every generation
                self.ga.save_model(self.ga.fittest_index, generation=gen + 1,
                                   train_decay=train_decay, train_repro=train_repro)
                
                if self.grapher is not None:
                    best_cnn = self.ga.subjects[self.ga.fittest_index]
                    self.create_replay_simulation(best_cnn)

                # Update generation plot
                if self.grapher is not None:
                    # track history of best fitness
                    if not hasattr(self, 'best_history'):
                        self.best_history = []
                    self.best_history.append(best_fitness)
                    # update evaluator context
                    self.evaluator.grapher = self.grapher
                    self.evaluator.current_generation_max_fitness = best_fitness
                    # include per-bot fitnesses for colored series
                    self.grapher.enqueue_generation(gen + 1, self.best_history, fitness_scores)
                    self.grapher.process_queued()
                    # Clear tick-series for next generation window
                    self.grapher.reset_tick_metrics()
                
                # Reset for next generation
                self.ga.reset_fitness()
        finally:
            # Always close the multiprocessing pool, even if there's an exception
            self.evaluator.close_pool()
            
        print("\nEvolution completed!")
        return self.ga.subjects[self.ga.fittest_index]


class Environment:
    def __init__(self, world_size, noise_scale, quantization_step,
                 organism_positions=None, patch_home_clearance=None, patch_max_distance=None):
        self.world_size = world_size
        self.noise_scale = noise_scale
        self.quantization_step = quantization_step
        self.organism_positions = list(organism_positions) if organism_positions is not None else list(ORGANISM_POSITIONS)
        self.patch_home_clearance = PATCH_HOME_CLEARANCE if patch_home_clearance is None else patch_home_clearance
        self.patch_max_distance = PATCH_MAX_DISTANCE if patch_max_distance is None else patch_max_distance
        self.environment_type = ENVIRONMENT_TYPE
        self.time = 0.0  # For moving perlin noise
        self.hazard_mask = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.food_patches = []    # [x, y, ticks_left]
        self.hazard_patches = []  # [x, y, ticks_left]
        self.home_age = 0         # ticks since map 5 home source started fading
        self.terrain = self.generate_terrain()
    
    def generate_terrain(self):
        """Generate terrain based on environment type"""
        self.food_patches = []
        self.hazard_patches = []
        self.hazard_mask = torch.zeros_like(self.hazard_mask)
        self.home_age = 0
        if self.environment_type == 1:
            # Type 1: Energy masks (static terrain with energy sources)
            return self._generate_energy_mask_terrain()
        elif self.environment_type == 2:
            # Type 2: Sine waves
            return self._generate_sine_terrain()
        elif self.environment_type == 3:
            # Type 3: Moving perlin noise
            return self._generate_perlin_terrain()
        elif self.environment_type == 4:
            # Type 4: Uniform energy
            return self._generate_uniform_terrain()
        elif self.environment_type == 5:
            # Type 5: Home source + transient food patches + hidden hazards
            return self._generate_patch_terrain()
        else:
            # Default to sine waves
            return self._generate_sine_terrain()
    
    def _generate_energy_mask_terrain(self):
        """Generate static terrain with energy masks at starting positions"""
        terrain = torch.zeros((self.world_size, self.world_size), dtype=torch.float32, device=device)
        positions = torch.tensor(self.organism_positions, dtype=torch.long, device=device)
        if positions.numel() > 0:
            y_coords, x_coords = positions[:, 1], positions[:, 0]
            energy_radius = 1
            circle_mask = torch.zeros((self.world_size, self.world_size), device=device)
            circle_mask[y_coords, x_coords] = True
            circle_mask = circle_mask.unsqueeze(0).unsqueeze(0)
            circle_mask = torch.nn.functional.conv2d(circle_mask, torch.ones((1, 1, 2 * energy_radius + 1, 2 * energy_radius + 1), device=device), padding=energy_radius)
            circle_mask = circle_mask.squeeze(0).squeeze(0)
            circle_mask = circle_mask > 0
            terrain[circle_mask] = STARTING_POSITION_TERRAIN_BOOST
        return torch.clamp(terrain, 0, 1)
    
    def _generate_uniform_terrain(self):
        """Generate flat terrain with the same energy everywhere"""
        return torch.full((self.world_size, self.world_size), UNIFORM_TERRAIN_ENERGY, dtype=torch.float32, device=device)

    def _disc_mask(self, x, y, radius):
        """Boolean disc on the wrapping world (the lattice is toroidal)."""
        coords = torch.arange(self.world_size, device=device)
        dx = (coords - x).abs()
        dy = (coords - y).abs()
        dx = torch.minimum(dx, self.world_size - dx).view(1, -1)
        dy = torch.minimum(dy, self.world_size - dy).view(-1, 1)
        return (dx * dx + dy * dy) <= radius * radius

    def _home_mask(self):
        mask = torch.zeros((self.world_size, self.world_size), dtype=torch.bool, device=device)
        for x, y in self.organism_positions:
            mask |= self._disc_mask(x, y, 1)
        return mask

    def _home_energy(self):
        """Current home-source terrain level (linear fade when HOME_SOURCE_FADE_TICKS > 0)."""
        if HOME_SOURCE_FADE_TICKS <= 0:
            return float(STARTING_POSITION_TERRAIN_BOOST)
        frac = max(0.0, 1.0 - self.home_age / float(HOME_SOURCE_FADE_TICKS))
        return float(STARTING_POSITION_TERRAIN_BOOST) * frac

    def _apply_home_source(self):
        self.terrain[self._home_mask()] = self._home_energy()

    def _random_patch_site(self):
        """Random site in the ring clearance < d <= max around a random starting position."""
        lo, hi = self.patch_home_clearance, self.patch_max_distance
        while True:
            hx, hy = random.choice(self.organism_positions)
            dx = random.randint(-hi, hi)
            dy = random.randint(-hi, hi)
            if not lo ** 2 < dx * dx + dy * dy <= hi ** 2:
                continue
            x, y = (hx + dx) % self.world_size, (hy + dy) % self.world_size
            if not any(self._disc_mask(ox, oy, lo)[y, x] for ox, oy in self.organism_positions):
                return x, y

    def _spawn_patches(self, patches, count, lifetime, stagger=False):
        while len(patches) < count:
            x, y = self._random_patch_site()
            ticks = random.randint(1, lifetime) if stagger else lifetime
            patches.append([x, y, ticks])

    def _generate_patch_terrain(self):
        terrain = torch.zeros((self.world_size, self.world_size), dtype=torch.float32, device=device)
        self.terrain = terrain
        self._apply_home_source()
        # Staggered first lifetimes so patches don't all expire on the same tick
        self._spawn_patches(self.food_patches, FOOD_PATCH_COUNT, FOOD_PATCH_LIFETIME, stagger=True)
        self._spawn_patches(self.hazard_patches, HAZARD_PATCH_COUNT, HAZARD_PATCH_LIFETIME, stagger=True)
        for x, y, _ in self.food_patches:
            terrain[self._disc_mask(x, y, FOOD_PATCH_RADIUS)] = FOOD_PATCH_ENERGY
        self._rebuild_hazard_mask()
        return terrain

    def _rebuild_hazard_mask(self):
        self.hazard_mask = torch.zeros_like(self.hazard_mask)
        for x, y, _ in self.hazard_patches:
            self.hazard_mask[self._disc_mask(x, y, HAZARD_PATCH_RADIUS)] = 1.0

    def _step_patches(self):
        """Age patches and the home source; expired food leaves bare ground, then food respawns and home fades."""
        for patch in self.food_patches + self.hazard_patches:
            patch[2] -= 1
        for x, y, ticks in self.food_patches:
            if ticks <= 0:
                self.terrain[self._disc_mask(x, y, FOOD_PATCH_RADIUS)] = 0.0
        hazards_changed = any(ticks <= 0 for _, _, ticks in self.hazard_patches)
        self.food_patches = [p for p in self.food_patches if p[2] > 0]
        self.hazard_patches = [p for p in self.hazard_patches if p[2] > 0]
        self._spawn_patches(self.food_patches, FOOD_PATCH_COUNT, FOOD_PATCH_LIFETIME)
        self._spawn_patches(self.hazard_patches, HAZARD_PATCH_COUNT, HAZARD_PATCH_LIFETIME)
        if hazards_changed:
            self._rebuild_hazard_mask()
        for x, y, _ in self.food_patches:
            self.terrain[self._disc_mask(x, y, FOOD_PATCH_RADIUS)] = FOOD_PATCH_ENERGY
        self.home_age += 1
        self._apply_home_source()

    def _generate_sine_terrain(self):
        """Generate 2D sine-based terrain"""
        x = torch.arange(self.world_size, dtype=torch.float32, device=device)
        y = torch.arange(self.world_size, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        freq = self.noise_scale * NOISE_FREQUENCY_MULTIPLIER * (2.0 * np.pi)
        cx = self.world_size // 2
        cy = self.world_size // 2
        # Exponential radial decay from center to dampen amplitude
        dist = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        max_dist = torch.tensor(self.world_size / 2, dtype=torch.float32, device=device)
        radial_decay = torch.exp(-dist / (max_dist * TERRAIN_RADIAL_DECAY_SCALE))
        # Use cosine so that values are 1 at center (cos(0) = 1)
        values = torch.cos((xx - cx) * freq) * torch.cos((yy - cy) * freq)
        # Normalize to 0-1 (cosine ranges from -1 to 1)
        values = (values + 1.0) * 0.5
        # Shape distribution using power
        values = torch.pow(values, NOISE_POWER)
        # Apply radial decay
        values = values * radial_decay
        
        # Add 4 more energy sources 3px away from center in cardinal directions
        offset = 1
        sources = [
            (cx, cy - offset),  # up
            (cx, cy + offset),  # down
            (cx - offset, cy),   # left
            (cx + offset, cy)   # right
        ]
        
        for sx, sy in sources:
            source_values = torch.cos((xx - sx) * freq) * torch.cos((yy - sy) * freq)
            source_values = (source_values + 1.0) * 0.5
            # Apply same shaping and radial decay to source peaks
            source_values = torch.pow(source_values, NOISE_POWER) * (radial_decay**2)
            values = torch.maximum(values, source_values)
        
        # Apply dead mask similar to previous behavior
        dead_mask = values > ENV_NOISE_THRESHOLD
        values = values * dead_mask
        return torch.clamp(values, 0, 1)
    
    def _generate_perlin_terrain(self):
        """Generate perlin noise terrain by taking 2D slices of 3D perlin noise through time"""
        # Use CPU for coordinate generation to avoid GPU memory
        x = torch.arange(self.world_size, dtype=torch.float32)
        y = torch.arange(self.world_size, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # Convert to numpy for pnoise3 (keep on CPU)
        xx_np = xx.numpy()
        yy_np = yy.numpy()
        
        # Generate each octave separately with independent time progression
        noise_values = np.zeros((self.world_size, self.world_size), dtype=np.float32)
        
        for octave in range(NOISE_OCTAVES):
            # Each octave has its own time progression for independent morphing
            octave_time = self.time * (1.0 + octave * 0.3) + octave * 5.0
            
            # Base scale for this octave
            octave_scale = PERLIN_NOISE_SCALE * (2.0 ** octave)
            
            # Generate noise for this octave using 3D perlin noise
            # Sample 2D slices (x, y) at different time values (z)
            octave_noise = np.zeros((self.world_size, self.world_size), dtype=np.float32)
            for i in range(self.world_size):
                for j in range(self.world_size):
                    # Sample 3D perlin noise: (x, y, time)
                    # Time is the Z dimension, creating natural morphing as we move through time
                    octave_noise[i, j] = pnoise3(
                        xx_np[i, j] * octave_scale,
                        yy_np[i, j] * octave_scale,
                        octave_time,
                        octaves=1,
                        base=octave * 10
                    )
            
            # Add this octave with its independent amplitude modulation
            noise_values += octave_noise / (2.0 ** octave)
        
        # Normalize from perlin range to [0, 1]
        # Perlin noise with multiple octaves typically ranges roughly [-1, 1]
        values = torch.from_numpy(noise_values).to(device)
        values = (values + 1.0) * 0.5
        
        # Apply power shaping
        values = torch.pow(values, NOISE_POWER)
        
        # Apply dead mask
        dead_mask = values > ENV_NOISE_THRESHOLD
        values = values * dead_mask
        return torch.clamp(values, 0, 1)
    
    def compute_environment(self, topology_matrix, harvested_energy):
        """Terrain exchange is applied in OrganismManager; here only type-1 boosts and type-4 refill."""
        if self.environment_type == 1:
            # Type 1: Apply terrain boost at organism starting positions
            positions = torch.tensor(self.organism_positions, dtype=torch.long, device=device)
            if positions.numel() > 0:
                # Create 4 additional sources 3px away from each original position
                additional_positions = []
                for pos in positions:
                    x, y = pos[0].item(), pos[1].item()
                    offsets = [(-5, 0), (5, 0), (0, -5), (0, 5)]
                    for dx, dy in offsets:
                        new_x, new_y = x + dx, y + dy
                        if 0 <= new_x < self.world_size and 0 <= new_y < self.world_size:
                            additional_positions.append([new_x, new_y])
                
                if additional_positions:
                    additional_positions_tensor = torch.tensor(additional_positions, dtype=torch.long, device=device)
                    all_positions = torch.cat([positions, additional_positions_tensor], dim=0)
                else:
                    all_positions = positions
                
                y_coords, x_coords = all_positions[:, 1], all_positions[:, 0]
                energy_radius = 1
                circle_mask = torch.zeros((self.world_size, self.world_size), device=device)
                circle_mask[y_coords, x_coords] = True
                circle_mask = circle_mask.unsqueeze(0).unsqueeze(0)
                circle_mask = torch.nn.functional.conv2d(circle_mask, torch.ones((1, 1, 2 * energy_radius + 1, 2 * energy_radius + 1), device=device), padding=energy_radius)
                circle_mask = circle_mask.squeeze(0).squeeze(0)
                circle_mask = circle_mask > 0
                self.terrain[circle_mask] = self.terrain[circle_mask] + STARTING_POSITION_TERRAIN_BOOST
        elif self.environment_type == 4:
            # In place: OrganismManager holds a reference to this tensor
            self.terrain.fill_(UNIFORM_TERRAIN_ENERGY)
        elif self.environment_type == 5:
            self._step_patches()

class OrganismManager:
    def __init__(self, world_size, organism_count, terrain, organism_positions=None):
        self.world_size = world_size
        self.terrain = terrain

        positions = list(organism_positions) if organism_positions is not None else list(ORGANISM_POSITIONS)
        self.positions = torch.tensor(positions, dtype=torch.long, device=device)
        self.topology_matrix = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.energy_matrix = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.hidden_channels = torch.zeros((HIDDEN_CHANNELS, world_size, world_size), dtype=torch.float32, device=device)
        self.rotation_matrix = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.parent_giver_dir = torch.full((world_size, world_size), -1, dtype=torch.long, device=device)
        self.new_cell_candidates = torch.zeros((world_size, world_size), dtype=torch.bool, device=device)
        self.pending_birth_energy = torch.zeros((world_size, world_size), dtype=torch.float32, device=device)
        self.destroyed_energy = 0.0
        self._tick_destroyed = torch.zeros((), device=device, dtype=torch.float32)
        self._has_new_cell_candidates = False
        self._initialize_topology()
        
        # Reproduction parameters
        self.reproduction_threshold = REPRODUCTION_THRESHOLD
        
        # Energy distribution CNN
        self.energy_distribution_cnn = EnergyDistributionCNN(device)
        self._init_ring_accum_weight()
        self._init_giver_dir_gather()
        self.last_energy_flux = torch.zeros((8, world_size, world_size), dtype=torch.float32, device=device)

    @staticmethod
    def _make_ring_accum_weight(device):
        """Conv weight that scatters 8 outbound ring channels onto destination cells."""
        weight = torch.zeros(1, 8, 3, 3, device=device, dtype=torch.float32)
        for g, (ci, cj) in enumerate(EnergyDistributionCNN._RING_CIJ):
            weight[0, g, 2 - ci, 2 - cj] = 1.0
        return weight

    def _init_ring_accum_weight(self):
        self._ring_accum_weight = self._make_ring_accum_weight(device)

    def _init_giver_dir_gather(self):
        ring_cij = EnergyDistributionCNN._RING_CIJ
        y_coords = torch.arange(self.world_size, device=device).view(self.world_size, 1).expand(self.world_size, self.world_size)
        x_coords = torch.arange(self.world_size, device=device).view(1, self.world_size).expand(self.world_size, self.world_size)
        source_y = []
        source_x = []
        oci_list = []
        ocj_list = []
        for g in range(8):
            sci, scj = ring_cij[g]
            oci, ocj = ring_cij[(g + 4) % 8]
            source_y.append((y_coords + sci - 1) % self.world_size)
            source_x.append((x_coords + scj - 1) % self.world_size)
            oci_list.append(oci)
            ocj_list.append(ocj)
        self._giver_source_y = torch.stack(source_y)
        self._giver_source_x = torch.stack(source_x)
        self._giver_oc = torch.tensor(oci_list, device=device, dtype=torch.long)
        self._giver_ocj = torch.tensor(ocj_list, device=device, dtype=torch.long)

    def _flush_tick_destroyed(self):
        self.destroyed_energy += self._tick_destroyed.item()
        self._tick_destroyed.zero_()

    def _shift_sum_ring(self, outbound):
        """Sum 8 directional outbound planes onto destination cells."""
        stacked = outbound.reshape(1, 8, self.world_size, self.world_size)
        padded = torch.nn.functional.pad(stacked, (1, 1, 1, 1), mode='circular')
        return torch.nn.functional.conv2d(padded, self._ring_accum_weight).squeeze(0).squeeze(0)

    def _inbound_energy_by_dir(self, outbound):
        """(8, H, W) energy received at each cell from neighbor in heading g."""
        opp = (torch.arange(8, device=device) + 4) % 8
        return outbound[opp[:, None, None], self._giver_source_y, self._giver_source_x]

    def _pump_flux(self, field, k_ring, live):
        """Active outflow J[g] = K[g] * x_i, regardless of the neighbor's level (can push uphill)."""
        return k_ring * (live * field).unsqueeze(0)

    def _scale_outbound_to_source(self, flux, source_amount):
        outbound = flux.sum(dim=0)
        scale = torch.where(
            outbound > source_amount,
            source_amount / outbound.clamp(min=1e-12),
            torch.ones_like(outbound),
        )
        return flux * scale
    
    def _initialize_topology(self):
        """Initialize topology and energy with organism positions"""
        if self.positions.numel() > 0:
            y_coords, x_coords = self.positions[:, 1], self.positions[:, 0]
            self.topology_matrix[y_coords, x_coords] = 1
            self.energy_matrix[y_coords, x_coords] = 1
            self.hidden_channels[:, y_coords, x_coords] = 0
            self.rotation_matrix[y_coords, x_coords] = 0
    
    def compute_topology(self):
        """Birth on empty cells whose energy already meets the reproduction threshold."""
        energy_mask = (self.topology_matrix == 0) & (self.energy_matrix >= self.reproduction_threshold)
        self.new_cell_candidates = energy_mask
        self._has_new_cell_candidates = energy_mask.any().item()
        if not self._has_new_cell_candidates:
            return
        
        inbound = self._inbound_energy_by_dir(self.last_energy_flux)
        total_weight = inbound.sum(dim=0)
        dominant_giver_dir = torch.argmax(inbound, dim=0)
        birth_mask = energy_mask & (total_weight > 0)
        self.parent_giver_dir[birth_mask] = dominant_giver_dir[birth_mask]
        rotation_bucket = (dominant_giver_dir - 2) % 8
        snapped_angles = rotation_bucket.float() * (torch.pi / 4)
        self.rotation_matrix[birth_mask] = snapped_angles[birth_mask]

        # Newborns start at 0; their first CNN step computes state from neighbors
        self.topology_matrix[energy_mask] = 1
        self.hidden_channels[:, energy_mask] = 0
        self.pending_birth_energy.zero_()
    
    def _apply_death(self, terrain):
        if terrain is not None:
            self.terrain = terrain
        live = self.topology_matrix > 0
        low_energy_mask = live & (self.energy_matrix < DEATH_THRESHOLD)
        self._tick_destroyed += (self.energy_matrix * low_energy_mask.float()).sum()
        self.energy_matrix[low_energy_mask] = 0
        self.topology_matrix[low_energy_mask] = 0
        self.hidden_channels[:, low_energy_mask] = 0
        self.rotation_matrix[low_energy_mask] = 0
        self.parent_giver_dir[low_energy_mask] = -1

    def _apply_env_coupling(self, k_env):
        """One-way uptake from terrain. Returns drink (cell gain)."""
        live = self.topology_matrix
        if not env_coupling_enabled:
            k_env = torch.zeros_like(k_env)
        k_env = k_env * live
        raw = k_env * torch.relu(self.terrain - self.energy_matrix)
        drink = torch.minimum(raw, self.terrain) * live
        self.energy_matrix = torch.clamp(self.energy_matrix + drink, min=0)
        self.terrain.copy_(torch.clamp(self.terrain - drink, min=0))
        return drink

    def _apply_metabolism(self, k_env=None):
        """Live cells pay (μ + ENV_COUPLING_COST * K_env / K_MAX) E into the sink."""
        live = self.topology_matrix
        rate = torch.full_like(self.energy_matrix, float(METABOLIC_DECAY))
        if k_env is not None and env_coupling_enabled:
            rate = rate + float(ENV_COUPLING_COST) * k_env / K_MAX
        heat = self.energy_matrix * live * rate.clamp(0.0, 1.0)
        self.energy_matrix = torch.clamp(self.energy_matrix - heat, min=0)
        self._tick_destroyed += heat.sum()

    def _apply_lattice_energy(self, k_energy):
        live = self.topology_matrix
        flux = self._pump_flux(self.energy_matrix, k_energy, live)
        flux = self._scale_outbound_to_source(flux, self.energy_matrix)
        gamma = min(max(float(ENERGY_DECAY), 0.0), 1.0)
        heat = flux * gamma
        delivered = flux * (1.0 - gamma)
        self._tick_destroyed += heat.sum()
        unclamped = self.energy_matrix - flux.sum(dim=0) + self._shift_sum_ring(delivered)
        self.energy_matrix = torch.clamp(unclamped, min=0)
        self.last_energy_flux = delivered
        return delivered

    def _apply_hidden_output(self, hidden_logits):
        """Synchronous NCA update: next state is step(CNN over 3x3 neighborhood), live cells only."""
        live = self.topology_matrix.unsqueeze(0)
        self.hidden_channels = (hidden_logits > 0).float() * live
    
    def _apply_hazard(self, hazard_mask):
        """Cells on a hazard lose HAZARD_DRAIN of their energy into the sink; the CNN never sees the mask."""
        if hazard_mask is None:
            return
        loss = self.energy_matrix * self.topology_matrix * hazard_mask * min(max(float(HAZARD_DRAIN), 0.0), 1.0)
        self.energy_matrix = torch.clamp(self.energy_matrix - loss, min=0)
        self._tick_destroyed += loss.sum()

    def compute_energy(self, terrain, hazard_mask=None):
        """Death, CNN step, hidden NCA update, env coupling, metabolism, hazard drain, lattice energy."""
        self._tick_destroyed.zero_()
        self._apply_death(terrain)
        
        live = self.topology_matrix
        with torch.no_grad():
            k_env, k_energy, hidden_logits = self.energy_distribution_cnn(
                self.energy_matrix, self.terrain, self.hidden_channels, self.rotation_matrix, live
            )
        k_env = k_env * live
        k_energy = k_energy * live
        
        self._apply_hidden_output(hidden_logits)
        harvested_energy = self._apply_env_coupling(k_env)
        self._apply_metabolism(k_env)
        self._apply_hazard(hazard_mask)
        self._apply_lattice_energy(k_energy)
        
        empty_with_energy = (self.topology_matrix == 0) & (self.energy_matrix >= self.reproduction_threshold)
        self.new_cell_candidates = empty_with_energy
        self._has_new_cell_candidates = empty_with_energy.any().item()
        self.pending_birth_energy.zero_()
        
        self._flush_tick_destroyed()
        return harvested_energy

class Renderer:
    def __init__(self, world_size):
        self.world_size = world_size
        self.render_size = int(world_size * PIXEL_SCALE_FACTOR)
        self.render_mode = "org_energy"  # "org_top" or "org_energy"
        self.filters_enabled = True  # True = show organisms, False = environment only
        self.texture_id = None
        self.quad_vbo = None
        self.opengl_initialized = False
        self.left_margin = 300
        self.top_margin = 50
        self.bottom_margin = 50
        self.right_margin = 50
        self.debug_text_enabled = True
        self.org_energy_view_enabled = True
        self.hidden_view_enabled = True
    
    def toggle_render_mode(self):
        """Toggle between organism topology and energy visualization"""
        self.render_mode = "org_energy" if self.render_mode == "org_top" else "org_top"
        print(f"Render mode: {self.render_mode}")
    
    def toggle_filters(self):
        """Toggle between showing organisms (enabled) and environment only (disabled)"""
        self.filters_enabled = not self.filters_enabled
        if self.filters_enabled:
            print(f"Filters enabled - showing organisms ({self.render_mode})")
        else:
            print("Filters disabled - showing environment only")
    
    def toggle_debug_text(self):
        """Toggle debug text display"""
        self.debug_text_enabled = not self.debug_text_enabled
        if self.debug_text_enabled:
            print("Debug text enabled")
        else:
            print("Debug text disabled")
    
    def toggle_org_energy_view(self):
        """Toggle organism energy view visualization"""
        self.org_energy_view_enabled = not self.org_energy_view_enabled
        if self.org_energy_view_enabled:
            print("Org energy view enabled")
        else:
            print("Org energy view disabled")
    
    def toggle_hidden_view(self):
        """Toggle per-channel hidden color mix on cells"""
        self.hidden_view_enabled = not self.hidden_view_enabled
        print(f"Hidden channel colors: {'ON' if self.hidden_view_enabled else 'OFF'}")

    def render_text(self, x, y, text):
        """Render text at specified position"""
        try:
            # Use glRasterPos2f with current projection/modelview matrices
            glRasterPos2f(x, y)
            for char in text:
                glut.glutBitmapCharacter(glut.GLUT_BITMAP_8_BY_13, ord(char))
        except Exception as e:
            print(f"Text rendering error: {e}")
    
    def render_debug_info(self, simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger=None):
        """Render debug information overlay"""
#        print(f"Rendering debug info: {len(lines)} lines")  # Debug output
            
        # Save current OpenGL state
        glPushAttrib(GL_ALL_ATTRIB_BITS)
        
        # Set viewport for debug text (full window)
        window_width = self.render_size + self.left_margin + self.right_margin
        window_height = self.render_size + self.top_margin + self.bottom_margin
        glViewport(0, 0, window_width, window_height)
        
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, window_width, window_height, 0, -1, 1)  # Flip Y axis
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        
        # Disable texture mapping and other states that interfere with text rendering
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        
        # Set text color (bright green)
        glColor4f(0.0, 1.0, 0.0, 1.0)
        
        # Calculate text position (top-left corner, flipped coordinates)
        # Add top_margin offset so text doesn't clip at the top
        text_x = 10
        text_y = 20
        line_height = 15
        
        # Get actual FPS from logger
        actual_fps = logger.get_fps() if logger else 0.0
        
        # Render debug information
        lines = [
            f"FPS: {actual_fps:.1f}",
            f"",
            f"=== TOGGLES ===",
            f"Render Mode (m): {self.render_mode}",
            f"Org Energy View (b): {'ON' if self.org_energy_view_enabled else 'OFF'}",
            f"Hidden colors (q): {'ON' if self.hidden_view_enabled else 'OFF'}",
            f"Filters (n): {'ON' if self.filters_enabled else 'OFF'}",
            f"Env coupling (h): {'ON' if env_coupling_on else 'OFF'}",
            f"",
            f"=== ENVIRONMENT CONFIG ===",
            f"Noise Scale: {NOISE_SCALE}",
            f"Quantization Step: {QUANTIZATION_STEP}",
            f"Noise Frequency Multiplier: {NOISE_FREQUENCY_MULTIPLIER}",
            f"Noise Octaves: {NOISE_OCTAVES}",
            f"Noise Power: {NOISE_POWER}",
            f"",
            f"=== ORGANISM CONFIG ===",
            f"Seed Count: {ORGANISM_COUNT}",
            f"K_MAX: {K_MAX:.4f}",
            f"K_OPEN_BIAS: {K_OPEN_BIAS:.2f}",
            f"Lattice flux decay γ: {ENERGY_DECAY:.4f}",
            f"Metabolic decay μ: {METABOLIC_DECAY:.4f}",
            f"Coupling cost: {ENV_COUPLING_COST:.4f}",
            f"Reproduction Threshold: {REPRODUCTION_THRESHOLD:.4f}",
            f"Death Threshold: {DEATH_THRESHOLD:.4f}",
            f"Seed Boost: {STARTING_POSITION_TERRAIN_BOOST}",
            f"Home fade ticks: {HOME_SOURCE_FADE_TICKS}",
            f"",
            f"=== SIMULATION STATE ===",
        ]
        
        # Add simulation data if available
        if simulation_data:
            organism_energy = torch.sum(simulation_data['energy']).item()
            terrain_energy = torch.sum(simulation_data['terrain']).item()
            pending_energy = torch.sum(simulation_data['pending_birth_energy']).item()
            destroyed_energy = simulation_data['destroyed_energy']
            system_energy = organism_energy + terrain_energy + pending_energy + destroyed_energy
            topology_count = torch.sum(simulation_data['topology']).item()
            new_cells = torch.sum(simulation_data['new_cell_candidates']).item()
            
            lines.extend([
                f"System Energy: {system_energy:.2f}",
                f"Terrain Energy: {terrain_energy:.2f}",
                f"Organism Energy: {organism_energy:.2f}",
                f"Pending Birth Energy: {pending_energy:.2f}",
                f"Destroyed Energy: {destroyed_energy:.2f}",
                f"Cells: {topology_count:.0f}",
                f"New Cell Candidates: {new_cells:.0f}",
            ])

        # Render each line
        for i, line in enumerate(lines):
            self.render_text(text_x, text_y + (i * line_height), line)
        
        # Restore OpenGL state
        glPopAttrib()
        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
    
    def render(self, environment, topology, mask, new_cell_candidates=None, hidden_channels=None, hazard=None):
        """Render the current state using PyTorch tensors directly - GPU accelerated"""
        env_scaled = environment.clamp(0, 1)
        
        # Create RGBA image tensor
        image = torch.zeros((4, self.world_size, self.world_size), device=device, dtype=torch.float32)
        
        # Apply environment to all channels
        image[0] = 0.0 if hazard is None else hazard * 0.5  # Hazards: dark red (viewer only)
        image[1] = env_scaled  # Green channel  
        image[2] = env_scaled  # Blue channel
        image[3] = 1.0  # Alpha channel (fully opaque by default)
        
        # Only apply organism visualization if filters are enabled
        if self.filters_enabled:
            org = topology
            org_r = torch.ones_like(org)
            org_g = torch.ones_like(org)
            org_b = torch.ones_like(org)
            if hidden_channels is not None and self.hidden_view_enabled:
                rgb = hidden_channels.clamp(0, 1) * org
                # All-off stays white: energy is shown via alpha, which black would hide
                any_on = rgb.sum(dim=0) > 0
                org_r = torch.where(any_on, rgb[0], org_r)
                org_g = torch.where(any_on, rgb[1], org_g)
                org_b = torch.where(any_on, rgb[2], org_b)

            image[0] = torch.where(org.bool(), org_r, image[0])
            image[1] = torch.where(org.bool(), org_g, image[1])
            image[2] = torch.where(org.bool(), org_b, image[2])

            if self.render_mode == "org_energy" and self.org_energy_view_enabled:
                energy_fill = mask.clamp(min=0) / (1.0 + mask.clamp(min=0))
                background_alpha = env_scaled if hazard is None else torch.maximum(env_scaled, hazard)
                image[3] = org * torch.clamp(energy_fill, 0.1, 1) + (1 - org) * background_alpha
        
        return image
    
    def _setup_opengl(self):
        """Setup OpenGL components for GPU-accelerated rendering (OpenGL 2.1 compatible)"""
        # Create texture
        self.texture_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        
        # Create quad vertices for full-screen rendering (OpenGL 2.1 style)
        self.quad_vertices = np.array([
            -1.0, -1.0, 0.0, 0.0,  # Bottom-left
             1.0, -1.0, 1.0, 0.0,  # Bottom-right
             1.0,  1.0, 1.0, 1.0,  # Top-right
            -1.0,  1.0, 0.0, 1.0   # Top-left
        ], dtype=np.float32)
        
        # Create VBO (no VAO for OpenGL 2.1 compatibility)
        self.quad_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.quad_vbo)
        glBufferData(GL_ARRAY_BUFFER, self.quad_vertices.nbytes, self.quad_vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
    
    def update_texture(self, image_tensor):
        """Update OpenGL texture with minimal CPU transfer using GPU-optimized operations"""
        if not self.opengl_initialized:
            return
            
        # All processing stays on GPU until the very last step
        # Ensure tensor is on GPU
        from config import DEVICE_TYPE
        if image_tensor.device.type != 'cuda' and image_tensor.device.type != DEVICE_TYPE:
            image_tensor = image_tensor.to(device)
        
        # Upscale image tensor by sampling each pixel d times in each dimension
        if PIXEL_SCALE_FACTOR > 1:
            image_tensor = image_tensor.repeat_interleave(PIXEL_SCALE_FACTOR, dim=1).repeat_interleave(PIXEL_SCALE_FACTOR, dim=2)
        
        # Process entirely on GPU: clamp, scale, permute, convert to uint8
        image_tensor = image_tensor.clamp(0, 1) * PIXEL_SCALE
        image_tensor = image_tensor.permute(1, 2, 0)  # CHW -> HWC
        image_tensor = image_tensor.byte()  # Convert to uint8 on GPU
        
        # Only transfer to CPU at the very end for OpenGL texture upload
        # This is the minimal possible CPU transfer
        image_np = image_tensor.cpu().numpy()
        
        # Update OpenGL texture
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.render_size, self.render_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, image_np)
    
    def render_opengl(self, simulation_data=None, env_coupling_on=True, replay_mode=False, current_best_cnn=None, logger=None):
        """Render using OpenGL (OpenGL 2.1 compatible) with debug text"""
        if not self.opengl_initialized:
            return
            
        # Clear screen
        glClear(GL_COLOR_BUFFER_BIT)
        
        # Set viewport for world rendering (offset by margins)
        # OpenGL viewport Y is measured from bottom-left corner
        # Position world so its top edge aligns with debug text (top_margin from top)
        window_height = self.render_size + self.top_margin + self.bottom_margin
        # To have top_margin at top: viewport_y = window_height - top_margin - render_size
        # This positions the world's top edge at top_margin from the window top
        viewport_y = window_height - self.top_margin - self.render_size
        glViewport(self.left_margin, viewport_y, self.render_size, self.render_size)
        
        # Ensure correct matrix mode for world rendering
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        
        # Enable texture mapping and blending for alpha
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glBindTexture(GL_TEXTURE_2D, self.texture_id)
        
        # Render full-screen quad using immediate mode (no VBOs)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0)
        glVertex2f(-1.0, -1.0)  # Bottom-left
        glTexCoord2f(1.0, 0.0)
        glVertex2f(1.0, -1.0)   # Bottom-right
        glTexCoord2f(1.0, 1.0)
        glVertex2f(1.0, 1.0)     # Top-right
        glTexCoord2f(0.0, 1.0)
        glVertex2f(-1.0, 1.0)    # Top-left
        glEnd()
        
        # Render debug text overlay
        self.render_debug_info(simulation_data, env_coupling_on, replay_mode, current_best_cnn, logger)
        
        # Swap buffers
        glutSwapBuffers()
    

def seed_map5_layout(seed=None):
    """Pin map-5 patch RNG so training and testing see the same layout."""
    s = int(CNN_FITNESS_LAYOUT_SEED if seed is None else seed)
    random.seed(s)
    torch.manual_seed(s)
    return s


class Simulation:
    def __init__(self, enable_debug: bool = True, world_size=None,
                 organism_positions=None, patch_home_clearance=None, patch_max_distance=None):
        self.world_size = WORLD_SIZE if world_size is None else world_size
        if organism_positions is None:
            if world_size is None or world_size == WORLD_SIZE:
                organism_positions = list(ORGANISM_POSITIONS)
            else:
                c = self.world_size // 2
                organism_positions = [(c, c) for _ in range(ORGANISM_COUNT)]
        # Viewer / tests: same fixed layout as training when on map 5
        if ENVIRONMENT_TYPE == 5:
            seed_map5_layout()
        self.environment = Environment(
            self.world_size, NOISE_SCALE, QUANTIZATION_STEP,
            organism_positions=organism_positions,
            patch_home_clearance=patch_home_clearance,
            patch_max_distance=patch_max_distance,
        )
        self.organism_manager = OrganismManager(
            self.world_size, ORGANISM_COUNT, self.environment.terrain,
            organism_positions=organism_positions,
        )
        self.logger = Logger()
        self.tick = 0
        self.enable_debug = enable_debug
    
    def update_simulation(self):
        """Update one simulation tick"""
                
        # Compute energy decay and sharing
        harvested_energy = self.organism_manager.compute_energy(self.environment.terrain, self.environment.hazard_mask)
        self.environment.terrain = self.organism_manager.terrain
        
        # DISABLE topology expansion (major CPU bottleneck)
        self.organism_manager.compute_topology()
        
        # Compute environment changes
        self.environment.compute_environment(self.organism_manager.topology_matrix, harvested_energy)
        
        self.logger.update_fps()
       
        if self.enable_debug and self.tick % DEBUG_PRINT_INTERVAL == 0:
            debug_info = self.logger.get_debug_info()
            # Debug: Log total energy in system and terrain
            total_energy = torch.sum(self.organism_manager.energy_matrix).item()
            total_terrain = torch.sum(self.environment.terrain).item()
            total_pending = torch.sum(self.organism_manager.pending_birth_energy).item()
            system_energy = total_energy + total_terrain + total_pending + self.organism_manager.destroyed_energy
            self.logger.log_tick(self.tick, 0, debug_info, None, None, total_energy, total_terrain, system_energy)
       
        # Clear GPU cache periodically (interactive sim only; skipped during training)
        if self.enable_debug and self.tick % GPU_CACHE_CLEAR_INTERVAL == 0:
            gpu_handler.clear_cache()
            if self.environment.environment_type == 3:
                gc.collect()
                if device.type == 'mps':
                    torch.mps.empty_cache()
                elif device.type == 'cuda':
                    torch.cuda.empty_cache()
        
        self.tick += 1

        return {
            'terrain': self.environment.terrain,
            'hazard': self.environment.hazard_mask,
            'topology': self.organism_manager.topology_matrix,
            'energy': self.organism_manager.energy_matrix,
            'new_cell_candidates': self.organism_manager.new_cell_candidates,
            'hidden_channels': self.organism_manager.hidden_channels,
            'pending_birth_energy': self.organism_manager.pending_birth_energy,
            'destroyed_energy': self.organism_manager.destroyed_energy,
        }
    
    def reset_for_replay(self):
        """Reset simulation for replay with new CNN"""
        # Reset organism manager
        self.organism_manager = OrganismManager(self.world_size, ORGANISM_COUNT, self.environment.terrain)
        # Reset tick counter
        self.tick = 0
    

def clear_saved_networks():
    """Clear all saved .pt network files from data directory"""
    pattern = 'data/cnn_*.pt'
    files = glob.glob(pattern)
    for file in files:
        try:
            os.remove(file)
            print(f"Removed: {file}")
        except Exception as e:
            print(f"Error removing {file}: {e}")
    if files:
        print(f"Cleared {len(files)} saved network files")

def load_latest_cnn():
    """Load the latest saved CNN model and return it"""
    # Find all .pt files in data directory
    pattern = 'data/cnn_*_gen*_*.pt'
    files = glob.glob(pattern)
    
    if not files:
        print("No saved models found in data/ directory")
        return None
    
    # Sort by modification time (newest first)
    files.sort(key=os.path.getmtime, reverse=True)
    
    # Get the most recent file
    latest_file = files[0]
    
    try:
        # Create a CNN instance
        cnn = EnergyDistributionCNN(device)
        # Load the state dict
        state_dict = torch.load(latest_file, map_location=device)
        cnn.load_genome(state_dict)
        print(f"Loaded model: {latest_file}")
        return cnn
    except Exception as e:
        print(f"Couldn't load {latest_file}: {e}")
        return None

def start_cnn_evolution(grapher: Grapher | None = None, load_latest=False):
    """Start CNN evolution training"""
    print("Starting CNN Evolution Training...")
    # Set multiprocessing start method for PyTorch compatibility
    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method('spawn', force=True)
    print(f"Train world={TRAIN_WORLD_SIZE} max_time={CNN_TRAINING_MAX_TIME} "
          f"layouts={CNN_FITNESS_LAYOUTS} pop={CNN_POPULATION_SIZE} "
          f"patch ring={TRAIN_PATCH_HOME_CLEARANCE}–{TRAIN_PATCH_MAX_DISTANCE}")
    evolution_driver = CNNEvolutionDriver(
        TRAIN_WORLD_SIZE, epochs=CNN_TRAINING_EPOCHS, max_time=CNN_TRAINING_MAX_TIME
    )
    
    # Load latest model if requested
    if load_latest:
        if evolution_driver.ga.load_latest_model():
            # Copy loaded model to all subjects (as if it was the fittest from previous run)
            parent = evolution_driver.ga.subjects[0]
            for i in range(1, CNN_POPULATION_SIZE):
                # Copy CPPN parameters
                evolution_driver.ga.subjects[i].cppn.fc1.weight.data = parent.cppn.fc1.weight.data.clone()
                evolution_driver.ga.subjects[i].cppn.fc1.bias.data = parent.cppn.fc1.bias.data.clone()
                evolution_driver.ga.subjects[i].cppn.fc2.weight.data = parent.cppn.fc2.weight.data.clone()
                evolution_driver.ga.subjects[i].cppn.fc2.bias.data = parent.cppn.fc2.bias.data.clone()
                evolution_driver.ga.subjects[i].cppn.fc3.weight.data = parent.cppn.fc3.weight.data.clone()
                evolution_driver.ga.subjects[i].cppn.fc3.bias.data = parent.cppn.fc3.bias.data.clone()
                
                evolution_driver.ga.subjects[i].regenerate_from_cppn()
            # Mutate children before gen-1 eval so the first scores aren't 12 identical
            # re-scores of a genome trained under different physics / layouts.
            evolution_driver.ga.fittest_index = 0
            evolution_driver.ga.mutate()
            print("Loaded latest model, seeded population, mutated children for gen-1 diversity")
    
    evolution_driver.grapher = grapher
    best_cnn = evolution_driver.run_evolution()
    
    print(f"\nTraining completed! Best CNN parameters:")
    print(f"conv1 weight shape: {best_cnn.conv1.weight.data.shape}")
    print(f"conv2 weight shape: {best_cnn.conv2.weight.data.shape}")
    
    return best_cnn
    

def _morphological_measures(topology_np):
    """topology_np: (H, W) int/bool. Returns dict with lcf, ccc, cells."""
    labeled, n_components = ndimage_label(topology_np)
    if n_components == 0:
        return {"lcf": 0.0, "ccc": 0, "cells": 0}
    sizes = np.bincount(labeled.ravel())[1:]
    lcf = float(sizes.max() / sizes.sum())
    return {"lcf": lcf, "ccc": int(n_components), "cells": int(sizes.sum())}


def _sweep_worker(args):
    """Worker for one sweep run. Returns a metrics dict."""
    cpu_state_dict, world_size, ticks, steady_window, decay, repro, repeat_seed = args

    torch.manual_seed(repeat_seed)
    np.random.seed(repeat_seed)

    global _worker_device

    # Patch config in this process before any Simulation/OrganismManager is created
    import config as _cfg
    _cfg.ENERGY_DECAY = decay
    _cfg.REPRODUCTION_THRESHOLD = repro

    # Re-import the patched constants into this module's namespace so that
    # lattice flux heat (which uses the global ENERGY_DECAY) sees the new value
    import sys
    _self = sys.modules[__name__]
    _self.ENERGY_DECAY = decay
    _self.REPRODUCTION_THRESHOLD = repro

    cnn = EnergyDistributionCNN(_worker_device)
    cnn.load_state_dict(cpu_state_dict)

    sim = Simulation(enable_debug=False)
    sim.organism_manager.reproduction_threshold = repro
    sim.organism_manager.energy_distribution_cnn = cnn

    terrain_initial = sim.environment.terrain.sum().item()

    steady_start = max(0, ticks - steady_window)
    lcf_acc, ccc_acc, cells_acc, org_e_acc = [], [], [], []
    ticks_run = 0
    extinct = False

    for t in range(ticks):
        sim.update_simulation()
        ticks_run += 1
        cells = sim.organism_manager.topology_matrix.sum().item()
        if cells == 0:
            extinct = True
            break
        if t >= steady_start:
            topo_np = sim.organism_manager.topology_matrix.cpu().numpy().astype(np.int32)
            m = _morphological_measures(topo_np)
            lcf_acc.append(m["lcf"])
            ccc_acc.append(m["ccc"])
            cells_acc.append(m["cells"])
            org_e_acc.append(sim.organism_manager.energy_matrix.sum().item())

    if extinct:
        terrain_remaining = sim.environment.terrain.sum().item()
        tdf = (terrain_initial - terrain_remaining) / terrain_initial if terrain_initial > 0 else 0.0
        result = {
            "ticks_run": ticks_run,
            "cells_steady": 0.0,
            "lcf": 0.0,
            "ccc": 0,
            "tdf": tdf,
            "destroyed_energy_final": sim.organism_manager.destroyed_energy,
            "organism_energy_steady": 0.0,
            "extinct": 1,
        }
    else:
        terrain_remaining = sim.environment.terrain.sum().item()
        tdf = (terrain_initial - terrain_remaining) / terrain_initial if terrain_initial > 0 else 0.0
        result = {
            "ticks_run": ticks_run,
            "cells_steady": float(np.mean(cells_acc)) if cells_acc else 0.0,
            "lcf": float(np.mean(lcf_acc)) if lcf_acc else 0.0,
            "ccc": float(np.mean(ccc_acc)) if ccc_acc else 0.0,
            "tdf": tdf,
            "destroyed_energy_final": sim.organism_manager.destroyed_energy,
            "organism_energy_steady": float(np.mean(org_e_acc)) if org_e_acc else 0.0,
            "extinct": 0,
        }

    del cnn, sim
    _release_device_memory(_worker_device)
    return result


def _train_at_params(decay, repro, epochs, max_time):
    """Train a network at the given (decay, repro) parameters. Returns cpu_state_dict and model path."""
    import config as _cfg
    _cfg.ENERGY_DECAY = decay
    _cfg.REPRODUCTION_THRESHOLD = repro
    # Also patch module globals so Simulation picks them up in the main process
    import sys
    _self = sys.modules[__name__]
    _self.ENERGY_DECAY = decay
    _self.REPRODUCTION_THRESHOLD = repro

    print(f"\n{'='*60}")
    print(f"Training: decay={decay}  repro={repro}")
    print(f"{'='*60}")

    driver = CNNEvolutionDriver(WORLD_SIZE, epochs=epochs, max_time=max_time)
    best_cnn = driver.run_evolution(train_decay=decay, train_repro=repro)

    cpu_state_dict = {k: v.cpu().clone() for k, v in best_cnn.state_dict().items()}

    # Find the saved model file for this run
    pattern = f'data/cnn_{driver.ga.run_id}_d{decay}_r{repro}_gen*_*.pt'
    files = sorted(glob.glob(pattern), key=os.path.getmtime, reverse=True)
    model_path = files[0] if files else None

    return cpu_state_dict, model_path


def run_sweep(model_path=None, ticks=500, decay_vals=None, repro_vals=None,
              repeats=3, out_path="data/sweep_results.csv", steady_window=50,
              train=False, train_epochs=None, train_max_time=None):
    """Run parameter sweep over (decay, repro) grid and write CSV.

    If train=True, train a fresh network at each (decay, repro) point before sweeping it.
    If train=False, model_path must be provided and is used for all sweep points.
    """
    if decay_vals is None:
        decay_vals = [0.001, 0.002, 0.003, 0.005, 0.008]
    if repro_vals is None:
        repro_vals = [0.05, 0.10, 0.15, 0.20, 0.30]

    if multiprocessing.get_start_method(allow_none=True) is None:
        multiprocessing.set_start_method('spawn', force=True)

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else "data", exist_ok=True)
    fieldnames = ["train_decay", "train_repro", "model_path",
                  "decay", "repro", "repeat", "ticks_run", "cells_steady",
                  "lcf", "ccc", "tdf", "destroyed_energy_final", "organism_energy_steady", "extinct"]

    device_str = str(device)

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        train_combos = [(d, r) for d in decay_vals for r in repro_vals] if train else [(None, None)]

        for train_decay, train_repro in train_combos:
            # --- get the state dict for this training point ---
            if train:
                _epochs = train_epochs if train_epochs is not None else CNN_TRAINING_EPOCHS
                _max_time = train_max_time if train_max_time is not None else CNN_TRAINING_MAX_TIME
                cpu_state_dict, saved_model_path = _train_at_params(train_decay, train_repro, _epochs, _max_time)
            else:
                cnn = EnergyDistributionCNN(device)
                state_dict = torch.load(model_path, map_location=device)
                cnn.load_genome(state_dict)
                cpu_state_dict = {k: v.cpu().clone() for k, v in cnn.state_dict().items()}
                del cnn
                saved_model_path = model_path
                train_decay = None
                train_repro = None

            # --- sweep this network ---
            combos = [(d, r, rep) for d in decay_vals for r in repro_vals for rep in range(repeats)]
            args_list = [
                (cpu_state_dict, WORLD_SIZE, ticks, steady_window, d, r, rep)
                for d, r, rep in combos
            ]
            total = len(args_list)
            label = f"decay={train_decay} repro={train_repro}" if train else f"model={saved_model_path}"
            print(f"\nSweeping {label} — {total} runs")

            pool = multiprocessing.Pool(
                processes=TRAIN_WORKER_COUNT,
                initializer=_init_worker,
                initargs=(device_str,),
                maxtasksperchild=TRAIN_WORKER_MAX_TASKS,
            )
            try:
                for i, (result, (d, r, rep)) in enumerate(zip(pool.imap(_sweep_worker, args_list), combos)):
                    row = {"train_decay": train_decay, "train_repro": train_repro,
                           "model_path": saved_model_path,
                           "decay": d, "repro": r, "repeat": rep, **result}
                    writer.writerow(row)
                    f.flush()
                    status = "EXTINCT" if result["extinct"] else f"lcf={result['lcf']:.3f} ccc={result['ccc']:.1f} tdf={result['tdf']:.3f}"
                    print(f"  [{i+1}/{total}] decay={d} repro={r} repeat={rep} → {status}")
            finally:
                pool.close()
                pool.join()

            if not train:
                break  # single model, one pass

    print(f"\nSweep complete. Results written to {out_path}")


def main():
    """Main simulation loop with GPU-accelerated OpenGL rendering"""
    parser = argparse.ArgumentParser(
        description='Organism Evolution Simulation with CNN-based energy distribution',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
COMMAND-LINE ARGUMENTS:
  --train              Run CNN training mode (no OpenGL simulation)
                       Uses genetic algorithm to evolve CNN weights for energy distribution
  --graph              Show matplotlib training graphs (default: headless when TRAIN_HEADLESS=True)
  --load               Load the fittest model from the last generation of the last run
                       Works with --train or normal simulation mode

KEYBOARD CONTROLS (during simulation):
  ESC                  Quit the simulation
  m                    Toggle render mode (org_top / org_energy)
  n                    Toggle filters (show organisms / environment only)
  b                    Toggle organism energy view
  q                    Toggle hidden channel colors (channels 0/1/2 = R/G/B, all off = white)
  h                    Toggle harvesting (enable/disable energy harvest rate)
  r                    Reload simulation (preserves environment type)
  1                    Switch to environment type 1 (energy masks)
  2                    Switch to environment type 2 (sine waves)
  3                    Switch to environment type 3 (moving perlin noise)

CONFIGURATION PARAMETERS (from config.py):
  World Configuration:
    WORLD_SIZE              Grid size (default: 72)
    ORGANISM_COUNT          Number of starting organisms (default: 1)
  
  Environment Configuration:
    ENVIRONMENT_TYPE        Terrain type: 1=energy masks, 2=sine waves, 3=moving perlin noise, 4=uniform, 5=food patches + hidden hazards (default: 2)
    NOISE_SCALE             Terrain noise scale (default: 0.01)
    NOISE_FREQUENCY_MULTIPLIER  Frequency multiplier for terrain generation (default: 8)
    NOISE_OCTAVES           Number of noise octaves (default: 6)
    NOISE_POWER             Power shaping for terrain (default: 2)
    PERLIN_NOISE_SCALE      Base scale for perlin noise (default: 0.05)
    PERLIN_TIME_SPEED       Speed of perlin noise animation (default: 0.005)
  
  Organism Configuration:
    K_MAX                   Max K_env, and max total of a cell's 8 energy conductances (default: 0.5)
    K_OPEN_BIAS             Shifted-sigmoid offset; >0 makes K closed by default (default: 0.0)
    ENERGY_DECAY            γ: fraction of pumped lattice energy flux destroyed (default: 0.01)
    METABOLIC_DECAY         μ: live-cell energy fraction paid into the sink per tick (default: 0.01)
    ENV_COUPLING_COST       Extra upkeep fraction at full K_env, scaled by K_env / K_MAX (default: 0.05)
    REPRODUCTION_THRESHOLD  Energy threshold for cell reproduction (default: 0.1)
    DEATH_THRESHOLD         Energy threshold below which cells die (default: 0.05)
    STARTING_POSITION_TERRAIN_BOOST  Terrain energy boost at starting positions (default: 10.0)
  
  Rendering Configuration:
    RENDERING_FPS           Target rendering FPS (default: 30)
    PIXEL_SCALE_FACTOR      Pixel upscaling factor (default: calculated from WORLD_SIZE)
  
  CNN Training Configuration:
    CNN_POPULATION_SIZE     Number of CNNs in genetic algorithm population (default: 16)
    CNN_MUTATION_RATE       Probability of mutation per parameter (default: 0.01)
    CNN_MUTATION_MAGNITUDE  Magnitude of mutations (default: 0.01)
    CNN_TRAINING_EPOCHS     Number of generations to evolve (default: 100)
    CNN_TRAINING_MAX_TIME   Maximum simulation time per evaluation (default: 200)
  
  Performance Configuration:
    DEVICE_TYPE             Preferred device: "mps", "cuda", or "cpu" (default: "mps")
    GPU_CACHE_CLEAR_INTERVAL  Ticks between GPU cache clears (default: 10)

For more details, see config.py
        '''
    )
    parser.add_argument('--train', action='store_true', help='Run CNN training mode (no OpenGL sim)')
    parser.add_argument('--graph', action='store_true', help='Show matplotlib graphs during --train')
    parser.add_argument('--load', action='store_true', help='Load the fittest model from the last generation of the last run (works with --train or normal sim)')
    parser.add_argument('--sweep', action='store_true', help='Run parameter sweep over (decay, repro) grid')
    parser.add_argument('--model', type=str, default=None, help='Path to .pt checkpoint (required for --sweep without --train)')
    parser.add_argument('--ticks', type=int, default=500, help='Ticks per sweep run (default: 500)')
    parser.add_argument('--decay', type=float, nargs='+', default=None, help='Decay values to sweep')
    parser.add_argument('--repro', type=float, nargs='+', default=None, help='Repro threshold values to sweep')
    parser.add_argument('--repeats', type=int, default=3, help='Runs per (decay, repro) pair (default: 3)')
    parser.add_argument('--out', type=str, default='data/sweep_results.csv', help='Output CSV path')
    parser.add_argument('--steady-window', type=int, default=50, dest='steady_window',
                        help='Ticks at end to average metrics over (default: 50)')
    parser.add_argument('--train-sweep', action='store_true', dest='train_sweep',
                        help='With --sweep: train a fresh network at each (decay, repro) point before sweeping it')
    parser.add_argument('--train-epochs', type=int, default=None, dest='train_epochs',
                        help='Epochs per training run in --train-sweep (default: CNN_TRAINING_EPOCHS from config)')
    parser.add_argument('--train-max-time', type=int, default=None, dest='train_max_time',
                        help='Max ticks per eval during training in --train-sweep (default: CNN_TRAINING_MAX_TIME from config)')
    args = parser.parse_args()

    if args.sweep:
        if not args.train_sweep and not args.model:
            parser.error('--sweep requires --model PATH (or add --train-sweep to train fresh networks)')
        run_sweep(
            model_path=args.model,
            ticks=args.ticks,
            decay_vals=args.decay,
            repro_vals=args.repro,
            repeats=args.repeats,
            out_path=args.out,
            steady_window=args.steady_window,
            train=args.train_sweep,
            train_epochs=args.train_epochs,
            train_max_time=args.train_max_time,
        )
        return

    if args.train:
        # Clear saved networks at the beginning of training (only if not loading)
        if not args.load:
            clear_saved_networks()
        
        use_graph = (not TRAIN_HEADLESS) or args.graph
        if TRAIN_HEADLESS and not args.graph:
            print('Headless training mode (no matplotlib graphs)')
        elif args.graph:
            print('Training with matplotlib graphs')
        grapher = Grapher() if use_graph else None
        start_cnn_evolution(grapher, load_latest=args.load)
        return
    # Initialize OpenGL/GLUT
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
    glut.glutCreateWindow(b"Organism Simulation - OpenGL GPU Accelerated")
    
    # Setup OpenGL
    glEnable(GL_TEXTURE_2D)
    glClearColor(OPENGL_CLEAR_COLOR_R, OPENGL_CLEAR_COLOR_G, OPENGL_CLEAR_COLOR_B, OPENGL_CLEAR_COLOR_A)
    
    # Set up viewport and projection for full-screen rendering
    glViewport(0, 0, window_width, window_height)
    glMatrixMode(GL_PROJECTION)
    glLoadIdentity()
    glOrtho(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)
    glMatrixMode(GL_MODELVIEW)
    glLoadIdentity()
    
    simulation = Simulation()
    
    # Load model if requested
    if args.load:
        loaded_cnn = load_latest_cnn()
        if loaded_cnn is not None:
            simulation.organism_manager.energy_distribution_cnn = loaded_cnn
            print("Using loaded model in simulation")
        else:
            print("Failed to load model, using default CNN")
    
    renderer = Renderer(WORLD_SIZE)
    renderer.top_margin = top_margin
    renderer.bottom_margin = bottom_margin
    renderer.right_margin = right_margin
    input_handler = InputHandler(renderer)
    
    # Initialize OpenGL components after context is created
    renderer._setup_opengl()
    renderer.opengl_initialized = True
    
    # Print controls
    input_handler.print_controls()
    
    # Rendering frequency - simulation runs at MAXIMUM SPEED
    rendering_fps = RENDERING_FPS
    # Calculate rendering frequency based on target FPS (simulation runs at full speed)
    rendering_frequency = max(1, RENDERING_BASE_FPS // RENDERING_FPS)  # Calculate rendering frequency
    
    # Frame rate control variables
    last_frame_time = time.time()
    
    # Global variables for OpenGL callbacks
    global current_simulation, current_renderer, current_input_handler, main_args
    current_simulation = simulation
    current_renderer = renderer
    current_input_handler = input_handler
    main_args = args  # Store args for keyboard callback
    
    def display():
        """OpenGL display callback - only handles rendering when window needs redraw"""
        global current_renderer, env_coupling_enabled, replay_mode, current_best_cnn
        
        # Only render if we have data
        if last_sim_data is not None:
            # Update OpenGL texture and render
            current_renderer.update_texture(current_renderer.last_image)
            # Get logger from simulation for FPS display
            logger = current_simulation.logger if hasattr(current_simulation, 'logger') else None
            current_renderer.render_opengl(last_sim_data, env_coupling_enabled, replay_mode, current_best_cnn, logger)
    
    def keyboard(key, x, y):
        """OpenGL keyboard callback"""
        global current_renderer, current_simulation, main_args
        
        if key == 27:  # ESC
            glut.glutLeaveMainLoop()
        elif key == b'q':
            current_renderer.toggle_hidden_view()
        elif key == b'm':
            current_renderer.toggle_render_mode()
        elif key == b'n':
            current_renderer.toggle_filters()
        elif key == b'b':
            current_renderer.toggle_org_energy_view()
        elif key == b'h':
            global env_coupling_enabled
            env_coupling_enabled = not env_coupling_enabled
            print(f"Env coupling: {'ON' if env_coupling_enabled else 'OFF'}")
        elif key == b'r':
            # Reload simulation (preserve environment type)
            print("Reloading simulation...")
            global current_simulation
            current_env_type = current_simulation.environment.environment_type
            current_simulation = Simulation()
            # Restore environment type
            current_simulation.environment.environment_type = current_env_type
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
            if main_args.load:
                loaded_cnn = load_latest_cnn()
                if loaded_cnn is not None:
                    current_simulation.organism_manager.energy_distribution_cnn = loaded_cnn
                    print("Using loaded model in simulation")
            print(f"Simulation reloaded (environment type: {current_env_type})")
        elif key == b'1':
            # Switch to environment type 1 (energy masks)
            print("Switching to environment type 1 (energy masks)")
            import config
            config.ENVIRONMENT_TYPE = 1
            current_simulation.environment.environment_type = 1
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
        elif key == b'2':
            # Switch to environment type 2 (sine waves)
            print("Switching to environment type 2 (sine waves)")
            import config
            config.ENVIRONMENT_TYPE = 2
            current_simulation.environment.environment_type = 2
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
        elif key == b'3':
            # Switch to environment type 3 (moving perlin noise)
            print("Switching to environment type 3 (moving perlin noise)")
            import config
            config.ENVIRONMENT_TYPE = 3
            current_simulation.environment.environment_type = 3
            current_simulation.environment.time = 0.0
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
        elif key == b'4':
            print("Switching to environment type 4 (uniform energy)")
            import config
            config.ENVIRONMENT_TYPE = 4
            current_simulation.environment.environment_type = 4
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
        elif key == b'5':
            print("Switching to environment type 5 (food patches + hidden hazards)")
            import config
            config.ENVIRONMENT_TYPE = 5
            current_simulation.environment.environment_type = 5
            seed_map5_layout()
            current_simulation.environment.terrain = current_simulation.environment.generate_terrain()
            print(f"Map 5 layout seed={CNN_FITNESS_LAYOUT_SEED}")
    
    # Frame rate control - ONLY for rendering/OpenGL
    rendering_frame_counter = 0
    
    # Store last simulation data
    last_sim_data = None
    
    def idle():
        """OpenGL idle callback with proper frame rate limiting"""
        nonlocal rendering_frame_counter, last_sim_data, last_frame_time
        global current_simulation, current_renderer, current_best_cnn, replay_mode
        
        # Calculate time since last frame
        current_time = time.time()
        delta_time = current_time - last_frame_time
        
        # Update simulation at FULL SPEED - no frame limiting
        # Use replay simulation if in replay mode and it exists
        if replay_mode and hasattr(current_simulation, 'replay_simulation') and current_simulation.replay_simulation is not None:
            last_sim_data = current_simulation.replay_simulation.update_simulation()
        else:
            last_sim_data = current_simulation.update_simulation()
        
        # Render at limited frequency using last simulation data
        rendering_frame_counter += 1
        if rendering_frame_counter >= rendering_frequency and last_sim_data is not None:
            # Render using last simulation data
            # Create mask based on render mode
            if current_renderer.render_mode == "org_top":
                # Single channel mask for topology (not used in topology mode)
                mask = torch.zeros((WORLD_SIZE, WORLD_SIZE), device=device)
            else:
                # Single channel mask for energy
                mask = last_sim_data['energy']
            
            image_tensor = current_renderer.render(
                last_sim_data['terrain'], 
                last_sim_data['topology'], 
                mask,
                last_sim_data['new_cell_candidates'],
                last_sim_data.get('hidden_channels', None),
                last_sim_data.get('hazard', None),
            )
            
            # Store the rendered image for display() to use
            current_renderer.last_image = image_tensor
            
            # Trigger display update
            glut.glutPostRedisplay()
            
            rendering_frame_counter = 0
        
        # No frame rate limiting - simulation runs at MAXIMUM SPEED
        last_frame_time = time.time()
    
    # Set OpenGL callbacks
    glut.glutDisplayFunc(display)
    glut.glutKeyboardFunc(keyboard)
    glut.glutIdleFunc(idle)
    
    try:
        # Start OpenGL main loop
        glut.glutMainLoop()
    
    except KeyboardInterrupt:
        print("\nSimulation interrupted by Ctrl+C")
    
    finally:
        print("Simulation ended")

if __name__ == "__main__":
    main()
