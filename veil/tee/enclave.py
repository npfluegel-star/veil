"""The enclave process: runs INSIDE the Nitro enclave.

It loads the model's server.zip (evaluation material — no secret key), and over vsock it (a) produces
Nitro attestation documents bound to a client nonce + the committed server.zip hash, and (b) runs FHE
inference on ciphertext. Because it runs in the enclave, its measurement (PCRs) is what the client's
attestation check pins — so a verified client knows *this exact code + model* handled its (encrypted)
data. Combined with FHE, the enclave never sees plaintext either.
"""

from __future__ import annotations

import hashlib
import os

import cbor2

from concrete.ml.deployment import FHEModelServer
from veil.tee import nsm, transport


def run_enclave(deployment_dir: str, port: int = 5005):
    server = FHEModelServer(path_dir=deployment_dir)
    server.load()
    with open(os.path.join(deployment_dir, "server.zip"), "rb") as f:
        server_hash = hashlib.sha256(f.read()).digest()      # committed model measurement (into user_data)

    listener = transport.make_listener(port)
    while True:
        conn, _ = listener.accept()
        try:
            req = cbor2.loads(transport.recv(conn))
            op = req.get("op")
            if op == "attest":
                doc = nsm.attest(req["nonce"], user_data=server_hash)
                transport.send(conn, cbor2.dumps({"doc": doc}))
            elif op == "run":
                res = server.run(req["payload"], serialized_evaluation_keys=req["eval_keys"])
                transport.send(conn, cbor2.dumps({"result": res}))
            elif op == "dev_root":                            # local plumbing tests only
                transport.send(conn, cbor2.dumps({"root": nsm.dev_root_der()}))
            else:
                transport.send(conn, cbor2.dumps({"error": f"unknown op {op}"}))
        except Exception as e:
            try:
                transport.send(conn, cbor2.dumps({"error": str(e)[:200]}))
            except Exception:
                pass
        finally:
            conn.close()


if __name__ == "__main__":
    import sys
    run_enclave(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5005)
