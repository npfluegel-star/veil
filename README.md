# Veil — deployable private inference

**Run ML inference on encrypted data — and actually ship it.** Veil is the missing
**profile → serve → benchmark** layer on top of [Zama's Concrete-ML](https://github.com/zama-ai/concrete-ml).
All fully-homomorphic-encryption crypto is handled by production libraries — **no hand-rolled crypto**.

The path from *"Concrete-ML compiled my model"* to *"a private-inference service with known tradeoffs
someone can reproduce and deploy"* is a wasteland. Veil fills it:

| | |
|---|---|
| **`veil profile`** | Point at a model → will it compile to FHE, at what accuracy / latency / key-size cost, and what to fix. An FHE-readiness linter. |
| **`veil package` / `veil serve`** | Bundle + serve a model as a normal private-inference API (Docker + a `pip` client SDK). The server holds no secret key — it only ever touches ciphertext. |
| **`veil bench`** | An **honest, reproducible** benchmark of what private inference can *actually* do today — the reference the field lacks. |
| **`veil attest`** | Sign a model-integrity manifest; clients verify they're talking to the *committed* model, not a swapped/backdoored one. Trust-minimized, honest about its limits ([details](docs/attestation.md)). |
| **`veil tee-enclave` / `tee-host`** | **Verifiable *and* confidential** inference: run inside an **AWS Nitro enclave** that *proves* (hardware root of trust) it ran the committed code + model on your ciphertext. Privacy (FHE) + proven execution. Verifier + full stack built & tested; run it on Nitro hardware ([deploy](docs/tee-deploy.md)). |

## The honest frame

FHE inference today means **small models** — logistic regression, trees, small quantized nets — at
sub-second-to-seconds latency on CPU. Veil makes *that* real and deployable. It's not private GPT-4;
the honesty is the point. See the [benchmark](docs/benchmark.md) for real numbers.

## Quickstart

```bash
uv venv --python 3.11 .venv                                   # Concrete-ML needs Python < 3.13
uv pip install --python .venv/bin/python -e .

veil profile logistic_regression breast_cancer               # will it work, and at what cost?
veil package logistic_regression breast_cancer ./deploy      # bundle it
veil serve ./deploy --port 8000                              # serve private inference
```
```python
from veil.client import VeilClient
VeilClient("http://localhost:8000").predict_label(x)          # encrypt locally, server never sees x
```

Full walkthrough: [`docs/quickstart.md`](docs/quickstart.md).

## What the benchmark shows (sample)

| model | acc (float → FHE) | FHE==clear | latency/sample | eval keys |
|---|---|---|---|---|
| logistic_regression | 0.965 → 0.965 | ✅ | ~44 ms | 0 MB |
| decision_tree | 0.947 → 0.939 | ✅ | ~0.7 s | 74 MB |
| random_forest | 0.956 → 0.965 | ✅ | ~3.8 s | 74 MB |
| xgboost | 0.956 → 0.965 | ✅ | ~3.4 s | 74 MB |
| mlp (10-class NN) | — | — | crashes the compiler today | — |

FHE is **exact** (it reproduces the clear model, not an approximation). Tree ensembles need ~74 MB of
evaluation keys — the kind of practitioner fact you only learn by shipping. Numbers are reproducible:
`veil bench`.

## Layout

```
veil/profile.py   FHE-readiness profiler        veil/serve.py    FastAPI private-inference server
veil/bench.py     benchmark harness + matrix     veil/client.py   VeilClient SDK
veil/report.py    leaderboard generator          veil/cli.py      the `veil` CLI
docs/             stage-0 landscape memo, benchmark, quickstart
tests/            end-to-end serve + profiler tests
```

## Status

Early but working: Stages 0–4 done (landscape → benchmark → profiler → serving → CLI/Docker/docs).
Built on Concrete-ML 1.9. Contributions and honest numbers welcome.
