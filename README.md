# Veil — deployable private inference

Run machine-learning inference on **encrypted** data — and actually *ship* it. Veil is the missing
**profile → serve → benchmark** layer on top of [Zama's Concrete-ML](https://github.com/zama-ai/concrete-ml)
(all FHE handled by production libraries — no hand-rolled crypto).

The path from "Concrete-ML compiled my model" to "a private-inference service with known tradeoffs someone
can reproduce and deploy" is a wasteland. Veil fills it:

- **`veil profile`** — point it at a model → will it compile to FHE, and at what accuracy / latency / key-size
  cost, and what to change. An FHE-readiness linter.
- **`veil serve`** — the encrypt→infer→decrypt handshake, key management, and request/response wrapped as a
  normal deployable API (Docker + a `pip` client SDK).
- **`veil bench`** — an honest, reproducible benchmark of what private inference can *actually* do today.

## Status

Early. **Stage 0 (landscape + baseline) done** — see [`docs/stage0-landscape.md`](docs/stage0-landscape.md).
The Concrete-ML client/server deployment flow is reproduced end to end (`stage0_baseline.py`). Next: the
benchmark.

## The honest frame

FHE inference today means **small models** (logistic regression, trees, small quantized NNs) at
sub-second–seconds/inference on CPU. Veil is about making *that* real and deployable — not private GPT-4.
The honesty is the point.

## Setup

```bash
uv venv --python 3.11 .venv          # Concrete-ML needs Python < 3.13
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python stage0_baseline.py  # reproduce the deployment baseline
```
