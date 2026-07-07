"""Veil benchmark — the honest, reproducible reference for deployable private inference.

For each (model, dataset) it measures what a practitioner actually cares about before shipping FHE
inference: the accuracy cost (float -> quantized -> FHE), the latency (compile / keygen / per-sample
inference), and the deployment weights (client.zip / server.zip / evaluation-key sizes). Everything
runs on Concrete-ML's real deployment primitives, so the numbers reflect what you'd actually deploy.

Runs are honest about failure: if a model won't compile, that's recorded, not hidden.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import traceback
from dataclasses import dataclass, asdict, field

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from concrete.ml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

_TMP = "/tmp/veil_bench"


# --- datasets (standard, no cold-start) ------------------------------------------
def _breast_cancer():
    X, y = load_breast_cancer(return_X_y=True)
    return MinMaxScaler().fit_transform(X).astype(np.float32), y.astype(np.int64)


def _digits():
    X, y = load_digits(return_X_y=True)
    return MinMaxScaler().fit_transform(X).astype(np.float32), y.astype(np.int64)


DATASETS = {"breast_cancer": _breast_cancer, "digits": _digits}


# --- model builders (Concrete-ML classifiers) ------------------------------------
def _logreg():
    from concrete.ml.sklearn import LogisticRegression
    return LogisticRegression(n_bits=8)


def _decision_tree():
    from concrete.ml.sklearn import DecisionTreeClassifier
    return DecisionTreeClassifier(n_bits=6, max_depth=5)


def _random_forest():
    from concrete.ml.sklearn import RandomForestClassifier
    return RandomForestClassifier(n_bits=6, n_estimators=20, max_depth=4)


def _xgboost():
    from concrete.ml.sklearn import XGBClassifier
    return XGBClassifier(n_bits=6, n_estimators=20, max_depth=4)


def _mlp():
    from concrete.ml.sklearn import NeuralNetClassifier
    # w=a=3 keeps the circuit bit-width at 8 (vs 10 for 4-bit) -> a much lighter, reliably
    # deployable 10-class net; ~same accuracy. 4-bit compiles but the heavier circuit can
    # exhaust memory during FHE execution (the "crash" the first benchmark caught).
    return NeuralNetClassifier(
        module__n_layers=2, module__n_w_bits=3, module__n_a_bits=3,
        module__n_hidden_neurons_multiplier=1, max_epochs=50, lr=0.02, verbose=0,
    )


MODELS = {
    "logistic_regression": _logreg,
    "decision_tree": _decision_tree,
    "random_forest": _random_forest,
    "xgboost": _xgboost,
    "mlp": _mlp,
}

# the matrix we actually run (kept honest + quick: FHE inference is slow)
MATRIX = [
    ("logistic_regression", "breast_cancer"),
    ("decision_tree", "breast_cancer"),
    ("random_forest", "breast_cancer"),
    ("xgboost", "breast_cancer"),
    ("mlp", "breast_cancer"),        # a quantized NN that reliably deploys (binary)
    ("mlp", "digits"),               # 10-class NN: at the memory edge — may SIGSEGV (recorded honestly)
]


@dataclass
class Result:
    model: str
    dataset: str
    ok: bool = False
    error: str = ""
    n_samples_fhe: int = 0
    float_acc: float = 0.0          # sklearn-equivalent float baseline (full test set)
    quantized_acc: float = 0.0      # Concrete-ML clear (quantized) accuracy (full test set)
    fhe_matches_clear: str = ""     # e.g. "5/5" — FHE exactly reproduces the clear-quantized model
    compile_s: float = 0.0
    keygen_s: float = 0.0
    inference_ms: float = 0.0       # per encrypted sample, real FHE execution
    client_kb: float = 0.0
    server_kb: float = 0.0
    evalkey_mb: float = 0.0


def _dir_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def run_case(model_name, dataset_name, n_fhe=5, seed=0) -> Result:
    res = Result(model=model_name, dataset=dataset_name, n_samples_fhe=n_fhe)
    work = os.path.join(_TMP, f"{model_name}_{dataset_name}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    try:
        X, y = DATASETS[dataset_name]()
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed)
        model = MODELS[model_name]()
        model.fit(Xtr, ytr)

        clear_pred = model.predict(Xte, fhe="disable")
        res.quantized_acc = float((clear_pred == yte).mean())
        res.float_acc = _float_baseline(model_name, Xtr, ytr, Xte, yte)

        t = time.time(); model.compile(Xtr); res.compile_s = round(time.time() - t, 2)

        FHEModelDev(path_dir=work, model=model).save()
        server = FHEModelServer(path_dir=work); server.load()
        client = FHEModelClient(path_dir=work, key_dir=os.path.join(work, "keys"))
        t = time.time(); client.generate_private_and_evaluation_keys()
        res.keygen_s = round(time.time() - t, 2)
        eval_keys = client.get_serialized_evaluation_keys()

        Xs = Xte[:n_fhe]
        matches, tot = 0, 0.0
        for i in range(len(Xs)):
            enc = client.quantize_encrypt_serialize(Xs[i:i + 1])
            t = time.time()
            out = server.run(enc, serialized_evaluation_keys=eval_keys)
            tot += time.time() - t
            dec = client.deserialize_decrypt_dequantize(out)
            pred = int(np.argmax(dec, axis=1)[0]) if dec.ndim > 1 and dec.shape[1] > 1 \
                else int(dec.ravel()[0] > 0.5)
            matches += int(pred == int(clear_pred[i]))
        res.inference_ms = round(tot / len(Xs) * 1000, 1)
        res.fhe_matches_clear = f"{matches}/{len(Xs)}"
        res.client_kb = round(_dir_size(os.path.join(work, "client.zip")) / 1024, 1)
        res.server_kb = round(_dir_size(os.path.join(work, "server.zip")) / 1024, 1)
        res.evalkey_mb = round(len(eval_keys) / 1_048_576, 2)
        res.ok = True
    except Exception:
        res.error = traceback.format_exc().strip().splitlines()[-1][:200]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return res


def _float_baseline(model_name, Xtr, ytr, Xte, yte) -> float:
    """A plain (non-quantized) sklearn baseline, to expose the quantization accuracy cost."""
    try:
        if model_name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression as M; m = M(max_iter=2000)
        elif model_name == "decision_tree":
            from sklearn.tree import DecisionTreeClassifier as M; m = M(max_depth=5)
        elif model_name == "random_forest":
            from sklearn.ensemble import RandomForestClassifier as M; m = M(n_estimators=20, max_depth=4)
        elif model_name == "xgboost":
            from xgboost import XGBClassifier as M; m = M(n_estimators=20, max_depth=4, verbosity=0)
        elif model_name == "mlp":
            from sklearn.neural_network import MLPClassifier as M; m = M(max_iter=400)
        else:
            return 0.0
        m.fit(Xtr, ytr)
        return round(float((m.predict(Xte) == yte).mean()), 4)
    except Exception:
        return 0.0


def run_matrix(n_fhe=5):
    return [run_case(mo, ds, n_fhe=n_fhe) for mo, ds in MATRIX]


def _isolated(model, dataset, n_fhe, timeout=600):
    """Run one case in a subprocess so an FHE-compiler crash/timeout is recorded, not fatal."""
    import subprocess
    import sys
    fail = asdict(Result(model=model, dataset=dataset, n_samples_fhe=n_fhe))
    # torch (skorch NN) and Concrete's MLIR each load OpenMP; the duplicate runtime segfaults in the
    # OpenMP barrier for NN models. KMP_DUPLICATE_LIB_OK + single-threading the NN case avoids it.
    env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE")
    if model == "mlp":
        env["OMP_NUM_THREADS"] = "1"
    try:
        p = subprocess.run([sys.executable, "-m", "veil._runcase", model, dataset, str(n_fhe)],
                           capture_output=True, text=True, timeout=timeout, env=env)
        line = [l for l in p.stdout.splitlines() if l.startswith("VEIL_RESULT ")]
        if p.returncode == 0 and line:
            return json.loads(line[-1][len("VEIL_RESULT "):])
        fail["error"] = f"FHE compiler crashed / nonzero exit ({p.returncode})"
    except subprocess.TimeoutExpired:
        fail["error"] = f"timed out after {timeout}s (too slow to deploy)"
    return fail


if __name__ == "__main__":
    from pathlib import Path

    out = Path(__file__).resolve().parents[1] / "results"
    out.mkdir(exist_ok=True)
    results_path = out / "results.json"
    n_fhe_for = {"mlp": 3, "random_forest": 3, "xgboost": 3}   # heavier models = fewer encrypted samples
    results = []
    for mo, ds in MATRIX:
        print(f"running {mo} / {ds} ...", flush=True)
        r = _isolated(mo, ds, n_fhe_for.get(mo, 5))
        results.append(r)
        results_path.write_text(json.dumps(results, indent=2))   # crash-safe incremental write
        status = "OK" if r["ok"] else f"FAIL: {r['error']}"
        print(f"  {status}  quant_acc={r['quantized_acc']:.3f}  fhe={r['inference_ms']}ms  ({r['fhe_matches_clear']})")
    print(f"\nwrote {results_path}")
