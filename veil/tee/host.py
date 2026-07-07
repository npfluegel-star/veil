"""The host process: runs on the parent EC2 instance, outside the enclave.

It is an untrusted relay — it bridges the client's HTTP to the enclave's vsock, and serves the public
client.zip. It never holds the secret key (client-side) or a plaintext (FHE), and the client does not
trust it — the client trusts the enclave via the attestation the host merely forwards.
"""

from __future__ import annotations

import base64
import os

import cbor2

from veil.tee import transport


def build_host_app(deployment_dir: str, enclave_port: int = 5005, enclave_cid: int = None):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse

    def call_enclave(req: dict) -> dict:
        import time
        last = None
        for _ in range(30):                     # retry through enclave startup (~seconds to load)
            try:
                conn = transport.connect(enclave_port, enclave_cid)
                break
            except OSError as e:
                last = e
                time.sleep(0.5)
        else:
            raise RuntimeError(f"enclave unreachable on port {enclave_port}: {last}")
        try:
            transport.send(conn, cbor2.dumps(req))
            return cbor2.loads(transport.recv(conn))
        finally:
            conn.close()

    app = FastAPI(title="Veil TEE host relay", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "tee": True}

    @app.get("/client.zip")
    def client_zip():
        path = os.path.join(deployment_dir, "client.zip")
        if not os.path.exists(path):
            raise HTTPException(404, "client.zip not found")
        return FileResponse(path, media_type="application/zip", filename="client.zip")

    @app.post("/attestation")
    def attestation(nonce: str = Body(..., embed=True)):
        r = call_enclave({"op": "attest", "nonce": base64.b64decode(nonce)})
        if "error" in r:
            raise HTTPException(500, r["error"])
        return {"doc": base64.b64encode(r["doc"]).decode()}

    @app.post("/run")
    def run(eval_keys: str = Body(..., embed=True), payload: str = Body(..., embed=True)):
        r = call_enclave({"op": "run", "eval_keys": base64.b64decode(eval_keys),
                          "payload": base64.b64decode(payload)})
        if "error" in r:
            raise HTTPException(500, r["error"])
        return {"result": base64.b64encode(r["result"]).decode()}

    @app.get("/dev-root")   # local plumbing tests only (returns the enclave's throwaway dev root)
    def dev_root():
        r = call_enclave({"op": "dev_root"})
        return {"root": base64.b64encode(r["root"]).decode()}

    return app


def serve_host(deployment_dir: str, http_port: int = 8000, enclave_port: int = 5005,
               enclave_cid: int = None, host: str = "0.0.0.0"):
    import uvicorn
    uvicorn.run(build_host_app(deployment_dir, enclave_port, enclave_cid),
                host=host, port=http_port, log_level="warning")
