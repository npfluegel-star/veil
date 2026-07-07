"""Stage 0 baseline: reproduce Concrete-ML's real CLIENT/SERVER deployment flow end-to-end.

Not just encrypted inference — the actual deployment primitives Veil will wrap (FHEModelDev ->
client.zip/server.zip -> FHEModelClient keygen+encrypt -> FHEModelServer.run -> client decrypt).
Confirms the path works and captures first real numbers (latency, artifact + key sizes, accuracy).
"""

import os
import shutil
import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from concrete.ml.sklearn import LogisticRegression
from concrete.ml.deployment import FHEModelDev, FHEModelClient, FHEModelServer

FHE_DIR, KEY_DIR = "/tmp/veil_fhe", "/tmp/veil_keys"
for d in (FHE_DIR, KEY_DIR):
    shutil.rmtree(d, ignore_errors=True)


def dsize(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(path) for f in fs)


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

    model = LogisticRegression(n_bits=8)
    model.fit(Xtr, ytr)
    t = time.time(); model.compile(Xtr); compile_s = time.time() - t

    # DEV: serialize the FHE circuit + crypto params -> client.zip / server.zip
    FHEModelDev(path_dir=FHE_DIR, model=model).save()

    # SERVER: load the circuit
    server = FHEModelServer(path_dir=FHE_DIR); server.load()

    # CLIENT: generate keys, encrypt
    client = FHEModelClient(path_dir=FHE_DIR, key_dir=KEY_DIR)
    t = time.time(); client.generate_private_and_evaluation_keys(); keygen_s = time.time() - t
    eval_keys = client.get_serialized_evaluation_keys()

    Xs, ys = Xte[:5], yte[:5]
    fhe_pred, infer_total = [], 0.0
    for i in range(len(Xs)):
        enc = client.quantize_encrypt_serialize(Xs[i:i + 1])       # one sample at a time
        t = time.time()
        res = server.run(enc, serialized_evaluation_keys=eval_keys)
        infer_total += time.time() - t
        dec = client.deserialize_decrypt_dequantize(res)
        fhe_pred.append(int(np.argmax(dec, axis=1)[0]) if dec.ndim > 1 else int(dec.ravel()[0] > 0.5))
    infer_s = infer_total / len(Xs)
    fhe_pred = np.array(fhe_pred)
    clear_pred = model.predict(Xs, fhe="disable")

    print(f"compile:        {compile_s:.1f}s")
    print(f"keygen:         {keygen_s:.1f}s")
    print(f"inference:      {infer_s*1000:.0f} ms/sample")
    print(f"client.zip:     {dsize(os.path.join(FHE_DIR,'client.zip'))/1024:.0f} KB")
    print(f"server.zip:     {dsize(os.path.join(FHE_DIR,'server.zip'))/1024:.0f} KB")
    print(f"eval keys:      {len(eval_keys)/1_048_576:.1f} MB")
    print(f"FHE == clear:   {int((fhe_pred==clear_pred).sum())}/{len(Xs)}")
    print(f"FHE preds/true: {list(fhe_pred)} / {list(ys)}")
    assert (fhe_pred == clear_pred).all(), "deployment-flow FHE preds must match the clear model"
    print("\nSTAGE 0 BASELINE: PASS — Concrete-ML client/server deployment flow works end to end.")


if __name__ == "__main__":
    main()
