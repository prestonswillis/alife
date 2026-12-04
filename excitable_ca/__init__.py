"""Learned Cellular Automata with Excitable-Media Interfaces (V1.0).

Modular components:
  - InputEncoder: arbitrary spatial pulse injection on periodic 2D lattices.
  - ExcitableMediaSimulator: fixed-rule excitable dynamics for input & output media.
  - HiddenCA: homogeneous local 3x3 Moore NCA with shared parameters.
  - PropagationFieldGenerator: learned local directional conductances & thresholds.
  - OutputExcitationGenerator: learned local output excitation drive.
  - OutputDecoder: position-invariant channel-wide differentiable readout.
  - LearnedCAExcitableSystem: full coupled simulation system.
"""

from .media import ExcitableMediaSimulator, InputEncoder
from .model import (
    HiddenCA,
    LearnedCAExcitableSystem,
    OutputDecoder,
    OutputExcitationGenerator,
    PropagationFieldGenerator,
)
from .training import (
    HELDOUT_N,
    HELDOUT_SEED,
    XOR_INPUT_NAMES,
    XOR_OUTPUT_NAMES,
    blob_from_model,
    compatible,
    evaluate_grid_generalization,
    evaluate_xor,
    checkpoint_id_of_file,
    gene_code,
    gene_code_of_file,
    model_from_blob,
    sample_xor_batch,
    train_xor_job,
    xor_loss,
)

__all__ = [
    "InputEncoder",
    "ExcitableMediaSimulator",
    "HiddenCA",
    "PropagationFieldGenerator",
    "OutputExcitationGenerator",
    "OutputDecoder",
    "LearnedCAExcitableSystem",
    "XOR_INPUT_NAMES",
    "XOR_OUTPUT_NAMES",
    "HELDOUT_SEED",
    "HELDOUT_N",
    "sample_xor_batch",
    "xor_loss",
    "evaluate_xor",
    "evaluate_grid_generalization",
    "checkpoint_id_of_file",
    "gene_code",
    "gene_code_of_file",
    "blob_from_model",
    "model_from_blob",
    "compatible",
    "train_xor_job",
]
