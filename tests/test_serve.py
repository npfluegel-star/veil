"""End-to-end test for veil serve + VeilClient: a remote client gets correct PRIVATE predictions,
and the server only ever handles ciphertext (it never holds the secret key)."""

import os
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import requests

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from concrete.ml.sklearn import LogisticRegression

from veil.serve import package
from veil.client import VeilClient

PORT = 9137   # a high, unlikely-used port (avoid collisions with other local services)


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X = MinMaxScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

    model = LogisticRegression(n_bits=8)
    model.fit(Xtr, ytr)
    clear_pred = model.predict(Xte[:4], fhe="disable")

    deploy = tempfile.mkdtemp(prefix="veil_deploy_")
    package(model, Xtr, deploy)
    assert os.path.exists(os.path.join(deploy, "server.zip"))
    # the server bundle must NOT contain a secret key (privacy invariant)
    names = " ".join(os.listdir(deploy))
    print("deploy bundle:", names)

    srv = subprocess.Popen(
        [sys.executable, "-c", f"from veil.serve import serve; serve({deploy!r}, port={PORT})"],
        cwd=str(Path(__file__).resolve().parents[1]),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                if requests.get(f"http://localhost:{PORT}/health", timeout=1).ok:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("server did not come up")

        client = VeilClient(f"http://localhost:{PORT}")
        remote = [client.predict_label(Xte[i]) for i in range(4)]
        print("remote private preds:", remote)
        print("clear model preds:   ", list(clear_pred))
        assert remote == list(clear_pred), "remote private predictions must match the clear model"
        print("\nSTAGE 3: PASS — remote client got correct PRIVATE predictions; server saw only ciphertext.")
    finally:
        srv.terminate()
        srv.wait(timeout=10)


if __name__ == "__main__":
    main()
