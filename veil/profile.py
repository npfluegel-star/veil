"""veil profile — the FHE-readiness profiler.

Point it at a Concrete-ML model + calibration data and get a straight answer BEFORE you invest in
deployment: will it compile to FHE, what's the accuracy / latency / key-size cost, what's the circuit
bit-width (the main driver of FHE speed), and concrete suggestions to make it viable. This is the
linter that today doesn't exist — everyone rediscovers these limits by trial and error.
"""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass, field

import numpy as np

from concrete.ml.deployment import FHEModelClient, FHEModelDev, FHEModelServer

_TMP = "/tmp/veil_profile"


@dataclass
class Report:
    compiles: bool = False
    error: str = ""
    max_bit_width: int = 0            # circuit bit-width — the main driver of FHE latency
    float_acc: float = None
    quantized_acc: float = None
    fhe_matches_clear: str = ""
    compile_s: float = 0.0
    keygen_s: float = 0.0
    inference_ms: float = 0.0
    client_kb: float = 0.0
    server_kb: float = 0.0
    evalkey_mb: float = 0.0
    suggestions: list = field(default_factory=list)

    def render(self) -> str:
        if not self.compiles:
            s = ["FHE-readiness: ❌ WILL NOT COMPILE", f"  reason: {self.error}"]
            return "\n".join(s + ["", "suggestions:"] + [f"  - {x}" for x in self.suggestions])
        lines = [
            "FHE-readiness: ✅ COMPILES",
            f"  circuit bit-width : {self.max_bit_width}   (higher = slower; keep <= 8 if you can)",
            f"  latency/sample    : {self.inference_ms:.0f} ms   (compile {self.compile_s:.1f}s, keygen {self.keygen_s:.1f}s)",
            f"  deploy weights    : client {self.client_kb:.0f} KB / server {self.server_kb:.0f} KB / eval keys {self.evalkey_mb:.1f} MB",
        ]
        if self.quantized_acc is not None:
            delta = "" if self.float_acc is None else f"  (float {self.float_acc:.3f} → {self.quantized_acc:.3f})"
            lines.append(f"  accuracy (quant)  : {self.quantized_acc:.3f}{delta}")
            lines.append(f"  FHE == clear      : {self.fhe_matches_clear}  (FHE reproduces the clear model exactly)")
        return "\n".join(lines + ["", "suggestions:"] + [f"  - {x}" for x in self.suggestions])


def _dir_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def _max_bit_width(model):
    try:
        return int(model.fhe_circuit.graph.maximum_integer_bit_width())
    except Exception:
        return 0


def profile_model(model, X_calib, X_test=None, y_test=None, n_fhe=3, float_acc=None) -> Report:
    """Profile an (already-fitted) Concrete-ML model. X_calib drives compilation; X_test/y_test (if
    given) measure accuracy and drive the encrypted runs."""
    rep = Report(float_acc=float_acc)
    work = os.path.join(_TMP, "job")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work, exist_ok=True)
    try:
        t = time.time()
        model.compile(X_calib)
        rep.compile_s = round(time.time() - t, 2)
        rep.compiles = True
        rep.max_bit_width = _max_bit_width(model)

        FHEModelDev(path_dir=work, model=model).save()
        server = FHEModelServer(path_dir=work); server.load()
        client = FHEModelClient(path_dir=work, key_dir=os.path.join(work, "keys"))
        t = time.time(); client.generate_private_and_evaluation_keys()
        rep.keygen_s = round(time.time() - t, 2)
        eval_keys = client.get_serialized_evaluation_keys()
        rep.client_kb = round(_dir_size(os.path.join(work, "client.zip")) / 1024, 1)
        rep.server_kb = round(_dir_size(os.path.join(work, "server.zip")) / 1024, 1)
        rep.evalkey_mb = round(len(eval_keys) / 1_048_576, 2)

        Xs = (X_test if X_test is not None else X_calib)[:n_fhe]
        clear = model.predict(Xs, fhe="disable")
        matches, tot = 0, 0.0
        for i in range(len(Xs)):
            enc = client.quantize_encrypt_serialize(Xs[i:i + 1])
            t = time.time()
            out = server.run(enc, serialized_evaluation_keys=eval_keys)
            tot += time.time() - t
            dec = client.deserialize_decrypt_dequantize(out)
            pred = int(np.argmax(dec, axis=1)[0]) if dec.ndim > 1 and dec.shape[1] > 1 \
                else int(dec.ravel()[0] > 0.5)
            matches += int(pred == int(clear[i]))
        rep.inference_ms = round(tot / len(Xs) * 1000, 1)
        rep.fhe_matches_clear = f"{matches}/{len(Xs)}"
        if X_test is not None and y_test is not None:
            rep.quantized_acc = round(float((model.predict(X_test, fhe="disable") == y_test).mean()), 4)

        rep.suggestions = _suggest(rep)
    except Exception as e:
        rep.error = f"{type(e).__name__}: {str(e)[:180]}"
        rep.suggestions = _suggest_on_failure(rep.error)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return rep


def _suggest(rep: Report) -> list:
    out = []
    if rep.max_bit_width > 8:
        out.append(f"bit-width is {rep.max_bit_width} (>8) — lower n_bits / quantize more aggressively "
                   "to cut latency, or use a shallower model.")
    if rep.inference_ms > 2000:
        out.append("latency > 2s/sample — consider a linear model or fewer/shallower trees for interactive use.")
    if rep.float_acc is not None and rep.quantized_acc is not None and rep.float_acc - rep.quantized_acc > 0.03:
        out.append(f"quantization costs {(rep.float_acc-rep.quantized_acc)*100:.1f} pts accuracy — raise n_bits "
                   "(costs latency) or retrain with quantization-aware training.")
    if not out:
        out.append("looks deployable as-is. Ship it: `veil serve`.")
    return out


def _suggest_on_failure(err: str) -> list:
    out = ["this model does not compile to FHE as configured."]
    low = err.lower()
    if "bit" in low or "width" in low or "precision" in low:
        out.append("likely a precision/bit-width limit — lower n_bits (e.g. 6 or 4) and retry.")
    if "not supported" in low or "unsupported" in low or "operator" in low:
        out.append("an operator/layer isn't FHE-supported — swap it for a Concrete-ML-supported equivalent.")
    out.append("start from a known-good model (LogisticRegression n_bits=8) and add complexity gradually.")
    return out
