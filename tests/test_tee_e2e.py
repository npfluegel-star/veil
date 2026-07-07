"""Local end-to-end plumbing test for the TEE stack: enclave <-> host <-> client, the full
attestation-then-private-inference flow. Uses the DEV NSM (a synthetic doc over a throwaway P-384
chain, NOT AWS) and TCP standing in for vsock — so it exercises all the wiring on a laptop. The
security claim needs real Nitro hardware; this proves the code is correct end to end.
"""

import base64
import hashlib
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
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from concrete.ml.sklearn import LogisticRegression

from veil.serve import package
from veil.client import VeilClient
from veil.tee import nsm

ENCLAVE_PORT = 5099
HTTP_PORT = 9140


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X = MinMaxScaler().fit_transform(X).astype(np.float32); y = y.astype(np.int64)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    model = LogisticRegression(n_bits=8); model.fit(Xtr, ytr)
    clear = model.predict(Xte[:3], fhe="disable")

    d = tempfile.mkdtemp(prefix="veil_tee_")
    package(model, Xtr, d)
    server_hash = hashlib.sha256(open(os.path.join(d, "server.zip"), "rb").read()).digest()

    env = dict(os.environ, VEIL_TEE_DEV="1")
    enclave = subprocess.Popen([sys.executable, "-m", "veil.tee.enclave", d, str(ENCLAVE_PORT)],
                               cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    host = subprocess.Popen(
        [sys.executable, "-c",
         f"from veil.tee.host import serve_host; serve_host({d!r}, http_port={HTTP_PORT}, enclave_port={ENCLAVE_PORT})"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(80):
            try:
                if requests.get(f"http://localhost:{HTTP_PORT}/health", timeout=1).ok:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("host did not come up")

        # the client's trusted root is the enclave's dev root (in real use: the AWS Nitro root)
        dev_root = base64.b64decode(requests.get(f"http://localhost:{HTTP_PORT}/dev-root", timeout=10).json()["root"])

        # attested private inference: verify the enclave, then run encrypted
        c = VeilClient(f"http://localhost:{HTTP_PORT}", aws_root_der=dev_root,
                       expected_pcr0=nsm.DEV_PCR0, expected_server_sha256=server_hash)
        preds = [c.predict_label(Xte[i]) for i in range(3)]
        assert preds == list(clear), "attested TEE private preds must match the clear model"
        assert c.attestation["module_id"] == "dev-enclave"
        print("e2e: attestation verified + private inference correct through enclave<->host<->client")

        # wrong expected measurement -> refuses to run
        try:
            VeilClient(f"http://localhost:{HTTP_PORT}", aws_root_der=dev_root, expected_pcr0=b"\x00" * 48)
            raise AssertionError("should have rejected wrong PCR0")
        except ValueError:
            pass
        print("e2e: wrong enclave measurement rejected")
    finally:
        for p in (host, enclave):
            p.terminate()
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
    print("\nTEE FINISHED (plumbing): enclave <-> host <-> client attestation + private inference works end to end.")
