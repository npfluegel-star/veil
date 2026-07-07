"""veil serve — turn a compiled model into a deployable private-inference API.

Wraps Concrete-ML's client/server deployment primitives into a normal HTTP service:
  * package(model, X_calib, out_dir)  -> writes client.zip / server.zip (the deployment bundle)
  * build_app(out_dir)                -> a FastAPI app that serves client.zip and runs encrypted
                                         inference on ciphertext it CANNOT decrypt (no secret key)
  * serve(out_dir, host, port)        -> run it

The server only ever holds server.zip (evaluation material) and processes serialized ciphertext +
the client's public evaluation keys. It never has the secret key, so it structurally cannot see the
plaintext input or output. That property is the whole point.
"""

from __future__ import annotations

import base64
import os

from concrete.ml.deployment import FHEModelDev, FHEModelServer


def package(model, X_calib, out_dir: str) -> str:
    """Compile (if needed) and write the deployment bundle (client.zip / server.zip) to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    try:
        model.compile(X_calib)          # no-op / safe if already compiled
    except Exception:
        pass
    FHEModelDev(path_dir=out_dir, model=model).save()
    return out_dir


def build_app(deployment_dir: str):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import FileResponse

    server = FHEModelServer(path_dir=deployment_dir)
    server.load()
    app = FastAPI(title="Veil private inference", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "private": True}

    @app.get("/client.zip")
    def client_zip():
        path = os.path.join(deployment_dir, "client.zip")
        if not os.path.exists(path):
            raise HTTPException(404, "client.zip not found")
        return FileResponse(path, media_type="application/zip", filename="client.zip")

    @app.get("/manifest")
    def manifest():
        import json as _json
        path = os.path.join(deployment_dir, "manifest.json")
        if not os.path.exists(path):
            raise HTTPException(404, "no attestation manifest for this model")
        return _json.loads(open(path).read())

    @app.post("/run")
    def run(eval_keys: str = Body(..., embed=True), payload: str = Body(..., embed=True)):
        # both fields are base64; everything here is ciphertext + public keys — the server
        # holds no secret key, so it cannot decrypt the input or the output.
        result = server.run(
            base64.b64decode(payload),
            serialized_evaluation_keys=base64.b64decode(eval_keys),
        )
        return {"result": base64.b64encode(result).decode()}

    return app


def serve(deployment_dir: str, host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(build_app(deployment_dir), host=host, port=port, log_level="warning")
