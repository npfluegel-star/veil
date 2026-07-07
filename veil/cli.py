"""veil — a CLI for deployable private (FHE) inference.

    veil bench                         run the benchmark matrix -> results/ + docs/benchmark.md
    veil profile <model> <dataset>     FHE-readiness report for a model on a dataset
    veil package <model> <dataset> DIR compile + bundle a model for deployment (client.zip/server.zip)
    veil serve DIR [--port 8000]       serve a packaged bundle as a private-inference API

Then connect from anywhere with the client SDK:
    from veil.client import VeilClient
    VeilClient("http://host:8000").predict(x)
"""

from __future__ import annotations

import argparse
import sys

from sklearn.model_selection import train_test_split


def _fit(model_name, dataset_name):
    from veil.bench import DATASETS, MODELS
    X, y = DATASETS[dataset_name]()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    model = MODELS[model_name]()
    model.fit(Xtr, ytr)
    return model, Xtr, Xte, ytr, yte


def main(argv=None):
    from veil.bench import DATASETS, MODELS

    p = argparse.ArgumentParser(prog="veil", description="deployable private (FHE) inference")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("bench", help="run the benchmark matrix -> results + leaderboard")

    pr = sub.add_parser("profile", help="FHE-readiness of a model on a dataset")
    pr.add_argument("model", choices=list(MODELS))
    pr.add_argument("dataset", choices=list(DATASETS))

    pk = sub.add_parser("package", help="compile + bundle a model for deployment")
    pk.add_argument("model", choices=list(MODELS))
    pk.add_argument("dataset", choices=list(DATASETS))
    pk.add_argument("out", help="output deployment directory")

    at = sub.add_parser("attest", help="sign a model-integrity manifest for a packaged bundle")
    at.add_argument("dir", help="deployment directory (from `veil package`)")
    at.add_argument("--author", default="anonymous")
    at.add_argument("--model", default="model")

    sv = sub.add_parser("serve", help="serve a packaged bundle as a private-inference API")
    sv.add_argument("dir", help="deployment directory (from `veil package`)")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)

    tn = sub.add_parser("tee-enclave", help="run the enclave server (inside a Nitro enclave)")
    tn.add_argument("dir")
    tn.add_argument("--port", type=int, default=5005)

    th = sub.add_parser("tee-host", help="run the host relay for a TEE (enclave) deployment")
    th.add_argument("dir")
    th.add_argument("--http-port", type=int, default=8000)
    th.add_argument("--enclave-cid", type=int, default=16)
    th.add_argument("--enclave-port", type=int, default=5005)

    args = p.parse_args(argv)

    # NN models (torch) need single-threaded OpenMP to co-exist with Concrete's MLIR (avoids a
    # segfault). Set before the heavy imports below actually load torch/concrete.
    if getattr(args, "model", None) == "mlp":
        import os
        os.environ["OMP_NUM_THREADS"] = "1"

    if args.cmd == "bench":
        import runpy
        runpy.run_module("veil.bench", run_name="__main__")

    elif args.cmd == "profile":
        from veil.bench import _float_baseline
        model, Xtr, Xte, ytr, yte = _fit(args.model, args.dataset)
        fa = _float_baseline(args.model, Xtr, ytr, Xte, yte)
        from veil.profile import profile_model
        print(profile_model(model, Xtr, Xte, yte, float_acc=fa).render())

    elif args.cmd == "package":
        from veil.serve import package
        model, Xtr, *_ = _fit(args.model, args.dataset)
        out = package(model, Xtr, args.out)
        print(f"packaged {args.model}/{args.dataset} -> {out} (client.zip, server.zip)")
        print(f"serve it with:  veil serve {out}")

    elif args.cmd == "attest":
        import os
        from veil.attest import gen_author_key, make_manifest
        sk, pk_hex = gen_author_key()
        m = make_manifest(args.dir, args.model, args.author, sk)
        with open(os.path.join(args.dir, "author_key.hex"), "w") as f:
            f.write(sk.private_bytes_raw().hex())        # author keeps this; do NOT ship it
        print(f"signed manifest -> {os.path.join(args.dir, 'manifest.json')}")
        print(f"author pubkey (give this to clients): {pk_hex}")
        print(f"  client_sha256: {m['client_sha256'][:16]}...  server_sha256: {m['server_sha256'][:16]}...")

    elif args.cmd == "serve":
        from veil.serve import serve
        print(f"serving {args.dir} on {args.host}:{args.port} (private inference; server sees only ciphertext)")
        serve(args.dir, host=args.host, port=args.port)

    elif args.cmd == "tee-enclave":
        from veil.tee.enclave import run_enclave
        run_enclave(args.dir, port=args.port)

    elif args.cmd == "tee-host":
        from veil.tee.host import serve_host
        print(f"TEE host relay on :{args.http_port} -> enclave cid {args.enclave_cid}:{args.enclave_port}")
        serve_host(args.dir, http_port=args.http_port, enclave_port=args.enclave_port,
                   enclave_cid=args.enclave_cid)


if __name__ == "__main__":
    sys.exit(main())
