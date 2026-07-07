"""Test model-integrity attestation: valid manifests verify; tampering + wrong author are rejected."""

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

from veil.attest import gen_author_key, make_manifest, verify

PORT = 9139


def test_manifest_verify_and_tamper():
    d = tempfile.mkdtemp()
    open(os.path.join(d, "client.zip"), "wb").write(b"PKfake-client-bundle")
    open(os.path.join(d, "server.zip"), "wb").write(b"fake-server-bundle")
    sk, pk = gen_author_key()
    m = make_manifest(d, "demo", "alice", sk)

    verify(m, b"PKfake-client-bundle", expected_pubkey=pk)          # valid -> no raise

    for bad in [
        lambda: verify(m, b"PKtampered-client", expected_pubkey=pk),        # tampered client.zip
        lambda: verify(m, b"PKfake-client-bundle", expected_pubkey="00" * 32),  # wrong author
    ]:
        try:
            bad(); raise AssertionError("should have rejected")
        except ValueError:
            pass
    # tampered signature
    m2 = dict(m, signature="00" * 64)
    try:
        verify(m2, b"PKfake-client-bundle"); raise AssertionError("bad sig accepted")
    except ValueError:
        pass
    print("unit: attestation verify + tamper-rejection OK")


def test_end_to_end_attested_serving():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    from concrete.ml.sklearn import LogisticRegression
    from veil.serve import package
    from veil.client import VeilClient

    X, y = load_breast_cancer(return_X_y=True)
    X = MinMaxScaler().fit_transform(X).astype(np.float32); y = y.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    model = LogisticRegression(n_bits=8); model.fit(Xtr, ytr)
    clear = model.predict(Xte[:3], fhe="disable")

    d = tempfile.mkdtemp(prefix="veil_attest_")
    package(model, Xtr, d)
    sk, pk = gen_author_key()
    make_manifest(d, "logistic_regression/breast_cancer", "alice", sk)

    srv = subprocess.Popen(
        [sys.executable, "-c", f"from veil.serve import serve; serve({d!r}, port={PORT})"],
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
        # correct author key -> verifies + serves
        c = VeilClient(f"http://localhost:{PORT}", author_pubkey=pk)
        preds = [c.predict_label(Xte[i]) for i in range(3)]
        assert preds == list(clear), "attested private preds must match the clear model"
        assert c.manifest["author"] == "alice"
        # wrong author key -> refuses to run
        try:
            VeilClient(f"http://localhost:{PORT}", author_pubkey="00" * 32)
            raise AssertionError("should have rejected wrong author key")
        except ValueError:
            pass
        print("e2e: attested private inference OK; wrong author key rejected")
    finally:
        srv.terminate(); srv.wait(timeout=10)


if __name__ == "__main__":
    test_manifest_verify_and_tamper()
    test_end_to_end_attested_serving()
    print("\nSTAGE 5: PASS — verifiable model-integrity attestation works end to end.")
