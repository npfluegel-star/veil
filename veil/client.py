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

import numpy as np
import requests

from concrete.ml.deployment import FHEModelClient


class VeilClient:
    def __init__(self, url: str, key_dir: str = None):
        self.url = url.rstrip("/")
        work = tempfile.mkdtemp(prefix="veil_client_")
        # fetch the public client bundle and build the local FHE client
        zip_bytes = requests.get(f"{self.url}/client.zip", timeout=30).content
        with open(os.path.join(work, "client.zip"), "wb") as f:
            f.write(zip_bytes)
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
