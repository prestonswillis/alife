"""Waveguide OR Router on Excitable Media.

Modular components:
  - InputEncoder: arbitrary spatial pulse injection on periodic 2D lattices.
  - ExcitableMediaSimulator: fixed-rule excitable dynamics with directional conductances.
  - HiddenCA: homogeneous local 3x3 Sobel NCA with shared bias-free parameters.
  - PropagationFieldGenerator: learned local directional conductances g(L,R,U,D) & thresholds theta.
  - OutputDecoder: position-invariant, grid-size-invariant differentiable readout.
  - WaveguideRouter: one neural CA shaping A's channel live; P reads A's wave.
"""

from .media import ExcitableMediaSimulator, InputEncoder
from .model import (
    HiddenCA,
    OutputDecoder,
    PropagationFieldGenerator,
    crop_port,
)
from .routing import (
    HELDOUT_N,
    HELDOUT_SEED,
    LOGIC_TARGETS,
    SINK_TARGET,
    TASK,
    WaveguideRouter,
    balanced_accuracy,
    checkpoint_id_of_file,
    evaluate_routing,
    fixed_sink,
    fixed_sites,
    split_ports,
    gene_code,
    gene_code_of_file,
    routing_blob_from_model,
    routing_loss,
    port_contrast_loss,
    output_ok,
    routing_model_from_blob,
    layout_solvable,
    sample_layouts,
    sample_jittered_layouts,
    curriculum_layout_at,
    FixedLayoutGate,
    torus_manhattan,
    sample_routing_batch,
    train_routing_job,
)

__all__ = [
    "InputEncoder",
    "ExcitableMediaSimulator",
    "HiddenCA",
    "PropagationFieldGenerator",
    "OutputDecoder",
    "crop_port",
    "HELDOUT_SEED",
    "HELDOUT_N",
    "LOGIC_TARGETS",
    "SINK_TARGET",
    "WaveguideRouter",
    "layout_solvable",
    "sample_layouts",
    "sample_jittered_layouts",
    "curriculum_layout_at",
    "FixedLayoutGate",
    "torus_manhattan",
    "sample_routing_batch",
    "routing_loss",
    "port_contrast_loss",
    "output_ok",
    "balanced_accuracy",
    "TASK",
    "evaluate_routing",
    "fixed_sites",
    "fixed_sink",
    "split_ports",
    "gene_code",
    "gene_code_of_file",
    "checkpoint_id_of_file",
    "routing_blob_from_model",
    "routing_model_from_blob",
    "train_routing_job",
]
