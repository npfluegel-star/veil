"""VeilClient — the client SDK for a Veil private-inference endpoint.

The client holds the SECRET key. It downloads the model's public client.zip from the server,
generates its keys once, then for each prediction: encrypt locally -> send ciphertext -> receive
ciphertext -> decrypt locally. The server never sees plaintext.

    from veil.client import VeilClient
    c = VeilClient("http://localhost:8000")
    c.predict(x)          # x: shape (n_features,) or (1, n_features)
"""

from __future__ import annotations

import base64
import os
import tempfile
import time
import zipfile

import numpy as np
import requests

from concrete.ml.deployment import FHEModelClient


class VeilClient:
    def __init__(self, url: str, key_dir: str = None, author_pubkey: str = None,
                 aws_root_der: bytes = None, expected_pcr0: bytes = None,
                 expected_server_sha256: bytes = None):
        """Verification options, weakest to strongest:
          * `author_pubkey` — software attestation: the client.zip matches an author-signed commitment.
          * `aws_root_der` (+ `expected_pcr0`) — TEE attestation: a Nitro enclave proves (via hardware
            root of trust) it is running the committed code/model on your ciphertext. The strongest —
            it proves the *execution*, closing the gap software attestation cannot.
        Either raises before doing any inference if verification fails."""
        self.url = url.rstrip("/")
        self.manifest = None
        self.attestation = None

        if aws_root_der is not None:                         # TEE (hardware) attestation
            import os as _os
            from veil.tee.verify import verify
            nonce = _os.urandom(16)
            doc_b64 = requests.post(f"{self.url}/attestation",
                                    json={"nonce": base64.b64encode(nonce).decode()},
                                    timeout=30).json()["doc"]
            self.attestation = verify(base64.b64decode(doc_b64), aws_root_der,
                                      expected_pcr0=expected_pcr0, expected_nonce=nonce)
            if expected_server_sha256 is not None and self.attestation.get("user_data") != expected_server_sha256:
                raise ValueError("enclave is serving a different model than committed (user_data mismatch)")

        work = tempfile.mkdtemp(prefix="veil_client_")
        zip_path = os.path.join(work, "client.zip")
        client_bytes = None
        for attempt in range(20):
            try:
                resp = requests.get(f"{self.url}/client.zip", timeout=30)
                if resp.ok and resp.content[:2] == b"PK":
                    client_bytes = resp.content
                    with open(zip_path, "wb") as f:
                        f.write(client_bytes)
                    if zipfile.is_zipfile(zip_path):
                        break
            except requests.RequestException:
                pass
            time.sleep(0.5)
        else:
            raise RuntimeError(f"could not fetch a valid client.zip from {self.url}/client.zip")

        if author_pubkey is not None:                    # verify model-integrity attestation
            from veil.attest import verify
            self.manifest = requests.get(f"{self.url}/manifest", timeout=30).json()
            verify(self.manifest, client_bytes, expected_pubkey=author_pubkey)
        self._client = FHEModelClient(path_dir=work, key_dir=key_dir or os.path.join(work, "keys"))
        self._client.generate_private_and_evaluation_keys()
        self._eval_keys = base64.b64encode(self._client.get_serialized_evaluation_keys()).decode()

    def predict(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        enc = self._client.quantize_encrypt_serialize(x)                     # encrypt locally
        resp = requests.post(
            f"{self.url}/run",
            json={"eval_keys": self._eval_keys, "payload": base64.b64encode(enc).decode()},
            timeout=600,
        )
        resp.raise_for_status()
        result = base64.b64decode(resp.json()["result"])
        dec = self._client.deserialize_decrypt_dequantize(result)            # decrypt locally
        return dec

    def predict_label(self, x):
        dec = self.predict(x)
        return int(np.argmax(dec, axis=1)[0]) if dec.ndim > 1 and dec.shape[1] > 1 \
            else int(dec.ravel()[0] > 0.5)
