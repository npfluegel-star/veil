"""Run ONE benchmark case in an isolated process (so an FHE-compiler crash can't kill the run).

Invoked by veil.bench as: python -m veil._runcase <model> <dataset> <n_fhe>
Prints the result as a single JSON line prefixed with VEIL_RESULT.
"""

import json
import sys
from dataclasses import asdict

from veil.bench import run_case

if __name__ == "__main__":
    model, dataset, n_fhe = sys.argv[1], sys.argv[2], int(sys.argv[3])
    r = run_case(model, dataset, n_fhe=n_fhe)
    print("VEIL_RESULT " + json.dumps(asdict(r)))
