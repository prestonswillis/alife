"""HyperNEAT / ES-HyperNEAT for cargo-lattice.

Default (ES_EVOLVABLE_SUBSTRATE=False): classic HyperNEAT —
NEAT evolves a CPPN that patterns CargoCNN kernels (GPU eval).

ES_EVOLVABLE_SUBSTRATE=True: PUREPLES QuadTree substrate phenotype
(CPU-bound neat RecurrentNetwork policy).
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import pickle
import uuid
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import neat
import torch

from .config import (
    DEST_INPUT_GAIN,
    ES_EVOLVABLE_SUBSTRATE,
    ES_POPULATION_SIZE,
    HIDDEN_CHANNELS,
)

_ROOT = Path(__file__).resolve().parent
_CONFIG_ES = _ROOT / "config_cppn_es_hyperneat"
_CONFIG_HN = _ROOT / "config_cppn_hyperneat"
ES_VERSION = "S"


def gene_code(genome) -> str:
    """Short id for one genome: NEAT key plus a hash of its genes."""
    chunks = [f"k{int(getattr(genome, 'key', 0))}"]
    for k in sorted(getattr(genome, "nodes", {}) or {}):
        n = genome.nodes[k]
        chunks.append(
            f"n{k}:{getattr(n, 'activation', '')}:{float(getattr(n, 'bias', 0.0)):.3f}"
        )
    conns = getattr(genome, "connections", {}) or {}
    for k in sorted(conns, key=lambda ck: (ck if isinstance(ck, tuple) else (ck,))):
        c = conns[k]
        chunks.append(
            f"c{k}:{float(getattr(c, 'weight', 0.0)):.3f}:{1 if getattr(c, 'enabled', True) else 0}"
        )
    digest = hashlib.sha1("\n".join(chunks).encode()).hexdigest()[:6].upper()
    return f"G{int(getattr(genome, 'key', 0)):03d}-{digest}"


def weight_code(state: dict) -> str:
    """Short id of the conv weights. Field training has no NEAT genome to name."""
    digest = hashlib.sha1()
    keys = [
        k for k in state
        if isinstance(k, str) and (k.startswith("conv1.") or k.startswith("conv2."))
    ]
    wrote = False
    for key in sorted(keys):
        value = state[key]
        if not torch.is_tensor(value):
            continue
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        wrote = True
    if not wrote:
        return "--------"
    return "W-" + digest.hexdigest()[:6].upper()


def gene_code_of_file(path: str) -> str:
    """Gene code stored beside a checkpoint, or computed from its genome sidecar."""
    side = path[:-3] + ".genome.pkl" if path.endswith(".pt") else path
    target = side if os.path.isfile(side) else path
    blob = None
    try:
        with open(target, "rb") as f:
            blob = pickle.load(f)
    except Exception:
        blob = None
    if isinstance(blob, dict):
        cached = blob.get("gene_code")
        if isinstance(cached, str) and cached:
            return cached
        genome = blob.get("genome")
        if genome is not None:
            return gene_code(genome)
        coded = weight_code(blob)
        if coded != "--------":
            return coded
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    except Exception:
        return "--------"
    if isinstance(state, dict):
        cached = state.get("gene_code")
        if isinstance(cached, str) and cached:
            return cached
        return weight_code(state)
    return "--------"


def es_params(version: str = ES_VERSION) -> dict:
    return {
        "initial_depth": 0 if version == "S" else 1 if version == "M" else 2,
        "max_depth": 1 if version == "S" else 2 if version == "M" else 3,
        "variance_threshold": 0.03,
        "band_threshold": 0.3,
        "iteration_level": 1,
        "division_threshold": 0.5,
        "max_weight": 5.0,
        "activation": "sigmoid",
    }


def load_neat_config(pop_size: Optional[int] = None, evolvable: Optional[bool] = None) -> neat.Config:
    use_es = ES_EVOLVABLE_SUBSTRATE if evolvable is None else bool(evolvable)
    path = _CONFIG_ES if use_es else _CONFIG_HN
    cfg = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(path),
    )
    if pop_size is not None:
        cfg.pop_size = int(pop_size)
    return cfg


# ---------------------------------------------------------------------------
# Classic HyperNEAT: NEAT CPPN → CNN kernels
# ---------------------------------------------------------------------------


class NeatCPPNAdapter:
    """Wrap neat FeedForwardNetwork with BasicCPPN-compatible kernel queries."""

    N_INPUTS = 5

    def __init__(self, net: neat.nn.FeedForwardNetwork, device, n_outputs: int):
        self.net = net
        self.device = device
        self.n_outputs = int(n_outputs)

    def quantize_parameters(self):
        return

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        rows = coords.detach().cpu().tolist()
        outs = []
        for row in rows:
            o = self.net.activate(row)
            if len(o) < self.n_outputs:
                o = list(o) + [0.0] * (self.n_outputs - len(o))
            outs.append(o[: self.n_outputs])
        return torch.tensor(outs, dtype=torch.float32, device=self.device)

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
            idx = torch.tensor(heads, dtype=torch.long, device=self.device).repeat_interleave(
                in_channels * taps
            )
        elif in_heads is not None:
            idx = torch.tensor(in_heads, dtype=torch.long, device=self.device).repeat_interleave(taps).repeat(
                out_channels
            )
        return self._select_heads(self.forward(coords), idx).view(
            out_channels, in_channels, kernel_size, kernel_size
        )

    def generate_bias(self, out_channels, heads=None, out_xy=None, out_ids=None):
        coords = self.coord_rows(1, out_channels, 1, out_xy, out_ids)
        idx = None if heads is None else torch.tensor(heads, dtype=torch.long, device=self.device)
        return self._select_heads(self.forward(coords), idx)


def cnn_from_genome(genome, config, cargo_cnn_cls, device):
    """Classic HyperNEAT: pattern a CargoCNN from a NEAT CPPN genome."""
    n_out = int(config.genome_config.num_outputs)
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    cnn = cargo_cnn_cls(device)
    # Replace BasicCPPN module with neat adapter (not an nn.Module).
    if "cppn" in cnn._modules:
        del cnn._modules["cppn"]
    object.__setattr__(cnn, "cppn", NeatCPPNAdapter(net, device, n_outputs=n_out))
    cnn.regenerate_from_cppn()
    cnn._neat_genome = genome
    cnn._neat_config_path = str(_CONFIG_HN)
    return cnn


# ---------------------------------------------------------------------------
# ES-HyperNEAT substrate phenotype (optional)
# ---------------------------------------------------------------------------


def cargo_substrate():
    from .pureples.shared.substrate import Substrate

    inputs: List[Tuple[float, float]] = []
    for band_y in (-0.9, -0.3, 0.3):
        for di in range(3):
            for dj in range(3):
                inputs.append(((dj - 1) * 0.5, band_y + (di - 1) * 0.15))
    outputs: List[Tuple[float, float]] = []
    for k in range(8):
        ang = k * (math.pi / 4.0)
        outputs.append((0.75 * math.cos(ang), 0.85 + 0.1 * math.sin(ang)))
    outputs.append((0.0, 1.0))
    return Substrate(inputs, outputs)


def build_phenotype(genome, config, version: str = ES_VERSION):
    from .pureples.es_hyperneat.es_hyperneat import ESNetwork

    cppn = neat.nn.FeedForwardNetwork.create(genome, config)
    es_net = ESNetwork(cargo_substrate(), cppn, es_params(version))
    phenotype = es_net.create_phenotype_network()
    return phenotype, int(es_net.activations), cppn


def _rotate_rf_45(flat9: List[float]) -> List[float]:
    ring = [2, 5, 8, 7, 6, 3, 0, 1]
    out = list(flat9)
    vals = [flat9[i] for i in ring]
    vals = vals[-1:] + vals[:-1]
    for i, idx in enumerate(ring):
        out[idx] = vals[i]
    return out


def _orient_rf(plane: torch.Tensor, y: int, x: int, face: int) -> List[float]:
    H, W = plane.shape
    cells = []
    for di in range(3):
        for dj in range(3):
            yy, xx = y + (di - 1), x + (dj - 1)
            if 0 <= yy < H and 0 <= xx < W:
                cells.append(float(plane[yy, xx].item()))
            else:
                cells.append(0.0)
    face = int(face) % 8
    g = [cells[i * 3:(i + 1) * 3] for i in range(3)]
    for _ in range((face // 2) % 4):
        g = [[g[2 - j][i] for j in range(3)] for i in range(3)]
    flat = [v for row in g for v in row]
    if face % 2:
        flat = _rotate_rf_45(flat)
    return flat


def _rotate_ring_vector(ring8: torch.Tensor, face: int) -> torch.Tensor:
    face = int(face) % 8
    if face == 0:
        return ring8
    return torch.roll(ring8, shifts=-face, dims=0)


class CargoESPolicy:
    """ES-HyperNEAT substrate policy (CPU). Used only when ES_EVOLVABLE_SUBSTRATE=True."""

    IN_CHANNELS = 3 + HIDDEN_CHANNELS
    OUT_CHANNELS = 8 + HIDDEN_CHANNELS

    def __init__(self, device, phenotype=None, activations: int = 3, genome=None, genome_key=None):
        self.device = device
        self.phenotype = phenotype
        self.activations = int(activations)
        self.genome = genome
        self.genome_key = genome_key
        self.conv1 = type("W", (), {"weight": type("T", (), {"data": torch.zeros(1), "shape": (0,)})()})()
        self.conv2 = type("W", (), {"weight": type("T", (), {"data": torch.zeros(1), "shape": (0,)})()})()

    def reset(self):
        if self.phenotype is not None:
            self.phenotype.reset()

    def state_dict(self):
        return {
            "_es_hyperneat": True,
            "genome": self.genome,
            "genome_key": self.genome_key,
            "activations": self.activations,
            "phenotype": self.phenotype,
        }

    def load_state_dict(self, state, strict=True):
        if not isinstance(state, dict) or not state.get("_es_hyperneat"):
            raise ValueError("not an ES-HyperNEAT policy checkpoint")
        self.genome = state["genome"]
        self.genome_key = state.get("genome_key")
        self.activations = int(state.get("activations", self.activations))
        if state.get("phenotype") is not None:
            self.phenotype = state["phenotype"]
        elif self.genome is not None:
            cfg = load_neat_config(evolvable=True)
            self.phenotype, acts, _ = build_phenotype(self.genome, cfg)
            self.activations = acts
        self.reset()

    def parameters(self):
        return iter(())

    def to(self, device):
        self.device = device
        return self

    def forward(self, cargo, source_mask, dest_mask, hidden_channels, rotation_matrix):
        device = cargo.device
        H, W = cargo.shape
        send = torch.zeros(8, H, W, device=device, dtype=torch.float32)
        hid = torch.zeros(HIDDEN_CHANNELS, H, W, device=device, dtype=torch.float32)
        if self.phenotype is None:
            return send, hid
        dest_in = dest_mask * float(DEST_INPUT_GAIN)
        activate_coords = set()
        ys, xs = torch.where(cargo > 0.5)
        for i in range(ys.numel()):
            activate_coords.add((int(ys[i]), int(xs[i])))
        dy, dx = torch.where(dest_mask > 0.5)
        for i in range(dy.numel()):
            cy, cx = int(dy[i]), int(dx[i])
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    yy, xx = cy + oy, cx + ox
                    if 0 <= yy < H and 0 <= xx < W:
                        activate_coords.add((yy, xx))
        for (y, x) in activate_coords:
            face = int(torch.round(rotation_matrix[y, x] / (math.pi / 4)).item()) % 8
            inputs = (
                _orient_rf(cargo, y, x, face)
                + _orient_rf(source_mask, y, x, face)
                + _orient_rf(dest_in, y, x, face)
            )
            out = None
            for _ in range(self.activations):
                out = self.phenotype.activate(inputs)
            if out is None:
                continue
            for d in range(min(8, len(out))):
                send[d, y, x] = float(out[d])
            send[:, y, x] = _rotate_ring_vector(send[:, y, x], face)
            if HIDDEN_CHANNELS > 0 and len(out) > 8:
                hid[0, y, x] = float(out[8])
        return send, hid

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


def policy_from_genome(genome, config, device, version: str = ES_VERSION) -> CargoESPolicy:
    phenotype, acts, _ = build_phenotype(genome, config, version)
    return CargoESPolicy(
        device, phenotype=phenotype, activations=acts, genome=genome, genome_key=getattr(genome, "key", None)
    )


# ---------------------------------------------------------------------------
# Population (NEAT) — HyperNEAT CNN or ES phenotype
# ---------------------------------------------------------------------------


class ESHyperNEATPopulation:
    """neat-python population: HyperNEAT CNNs or ES-HyperNEAT policies."""

    def __init__(self, device, pop_size: Optional[int] = None, cargo_cnn_cls=None, version: str = ES_VERSION):
        self.device = device
        self.version = version
        self.evolvable = bool(ES_EVOLVABLE_SUBSTRATE)
        self.cargo_cnn_cls = cargo_cnn_cls
        self.run_id = uuid.uuid4().hex[:4]
        self.config = load_neat_config(pop_size or int(ES_POPULATION_SIZE), evolvable=self.evolvable)
        self.population = neat.Population(self.config)
        self.population.add_reporter(neat.StdOutReporter(False))
        self.generation = 0
        self.fittest_index = 0
        self.fitness_scores: List[float] = []
        self.subjects: List = []
        self._genome_list: List = []
        self.best_genome = None
        self._rebuild_subjects()

    def _rebuild_subjects(self) -> None:
        items = sorted(self.population.population.items(), key=lambda kv: kv[0])
        self._genome_list = [g for _, g in items]
        if self.evolvable:
            self.subjects = [
                policy_from_genome(g, self.config, self.device, self.version) for g in self._genome_list
            ]
        else:
            if self.cargo_cnn_cls is None:
                raise RuntimeError("cargo_cnn_cls required for classic HyperNEAT")
            self.subjects = [
                cnn_from_genome(g, self.config, self.cargo_cnn_cls, self.device) for g in self._genome_list
            ]
        self.fitness_scores = [0.0] * len(self.subjects)

    def tell_and_step(self, fitnesses: Sequence[float]) -> Tuple[float, int]:
        self.fitness_scores = list(fitnesses)
        for g, fit in zip(self._genome_list, fitnesses):
            g.fitness = float(fit)
        best_i = int(max(range(len(fitnesses)), key=lambda i: fitnesses[i]))
        self.fittest_index = best_i
        best_fit = float(fitnesses[best_i])
        best_genome = self._genome_list[best_i]
        if self.best_genome is None or best_fit > float(getattr(self.best_genome, "fitness", -1e18)):
            self.best_genome = best_genome

        pop = self.population
        pop.reporters.start_generation(pop.generation)
        pop.reporters.post_evaluate(self.config, pop.population, pop.species, best_genome)
        pop.population = pop.reproduction.reproduce(
            self.config, pop.species, self.config.pop_size, pop.generation
        )
        if not pop.species.species:
            pop.population = pop.reproduction.create_new(
                self.config.genome_type, self.config.genome_config, self.config.pop_size
            )
        pop.species.speciate(self.config, pop.population, pop.generation)
        pop.reporters.end_generation(self.config, pop.population, pop.species)
        pop.generation += 1
        self.generation = pop.generation
        self._rebuild_subjects()
        return best_fit, best_i

    def best_policy(self):
        g = self.best_genome or self._genome_list[self.fittest_index]
        if self.evolvable:
            return policy_from_genome(g, self.config, self.device, self.version)
        return cnn_from_genome(g, self.config, self.cargo_cnn_cls, self.device)

    def best_cnn(self):
        return self.best_policy()

    def save_best(self, generation: int, fitness: float, directory: str = "data") -> str:
        os.makedirs(directory, exist_ok=True)
        genome = self.best_genome or self._genome_list[self.fittest_index]
        if self.evolvable:
            path = f"{directory}/cnn_es_{self.run_id}_gen{generation}_{fitness:.6f}.pkl"
            with open(path, "wb") as f:
                pickle.dump(
                    {
                        "_es_hyperneat": True,
                        "genome": genome,
                        "version": self.version,
                        "fitness": fitness,
                        "generation": generation,
                        "gene_code": gene_code(genome),
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        else:
            path = f"{directory}/cnn_es_{self.run_id}_gen{generation}_{fitness:.6f}.pt"
            cnn = cnn_from_genome(genome, self.config, self.cargo_cnn_cls, self.device)
            # Viewer-safe: tensor-only .pt (no NEAT genome — torch.load weights_only).
            blob = {
                k: v.detach().cpu()
                for k, v in cnn.state_dict().items()
                if k.startswith("conv1.") or k.startswith("conv2.")
            }
            torch.save(blob, path)
            # Sidecar genome for warm-start / breeding resume
            gpath = path.replace(".pt", ".genome.pkl")
            with open(gpath, "wb") as f:
                pickle.dump(
                    {
                        "_hyperneat": True,
                        "genome": genome,
                        "fitness": fitness,
                        "generation": generation,
                        "gene_code": gene_code(genome),
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        print(f"Saved model: {path}")
        return path

    def load_genome_file(self, path: str) -> bool:
        try:
            blob = None
            if path.endswith(".pkl"):
                with open(path, "rb") as f:
                    blob = pickle.load(f)
            else:
                # Prefer sidecar genome next to tensor .pt
                side = path.replace(".pt", ".genome.pkl")
                if os.path.isfile(side):
                    with open(side, "rb") as f:
                        blob = pickle.load(f)
                else:
                    blob = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(blob, dict) or not (blob.get("_es_hyperneat") or blob.get("_hyperneat")):
                return False
            if "genome" not in blob:
                return False
            founder = blob["genome"]
            keys = list(self.population.population.keys())
            seeded = {}
            for i, key in enumerate(keys):
                genome = copy.deepcopy(founder)
                genome.key = key
                genome.fitness = None
                if i > 0:
                    genome.mutate(self.config.genome_config)
                seeded[key] = genome
            self.population.population = seeded
            self.best_genome = seeded[keys[0]]
            pop = self.population
            pop.species.speciate(self.config, pop.population, pop.generation)
            self._rebuild_subjects()
            print(
                f"HyperNEAT: new population of {len(keys)} from {path} "
                f"(1 founder + {len(keys) - 1} mutants) run {self.run_id}"
            )
            return True
        except Exception as e:
            print(f"HyperNEAT: could not load genome ({e})")
            return False


def load_es_policy(path: str, device):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    if isinstance(blob, dict) and blob.get("_es_hyperneat") and "genome" in blob:
        cfg = load_neat_config(evolvable=True)
        return policy_from_genome(blob["genome"], cfg, device, blob.get("version", ES_VERSION))
    raise ValueError(f"not an ES-HyperNEAT checkpoint: {path}")
