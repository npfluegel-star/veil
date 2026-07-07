"""Veil — deployable private (FHE) inference: profile, serve, benchmark, on Concrete-ML."""

import os

# torch (skorch neural nets) and Concrete's MLIR compiler each ship an OpenMP runtime; the duplicate
# runtime segfaults when both are loaded (compiling an NN). This flag makes that safe. Set before any
# torch / concrete import — importing `veil` runs this first. (Neural-net cases also need single
# threading, OMP_NUM_THREADS=1, which the CLI/bench set per-model to avoid slowing everything down.)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"
