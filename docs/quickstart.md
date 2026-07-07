# Veil quickstart — private inference, end to end

Run ML inference on **encrypted** data. The server never sees the plaintext input or output; the
client holds the only secret key. All FHE is handled by Concrete-ML — no hand-rolled crypto.

## Install

```bash
uv venv --python 3.11 .venv        # Concrete-ML needs Python < 3.13
uv pip install --python .venv/bin/python -e .
```

## 1. Will my model even work? (`veil profile`)

Before investing in deployment, get a straight FHE-readiness answer:

```bash
veil profile logistic_regression breast_cancer
```
```
FHE-readiness: ✅ COMPILES
  circuit bit-width : 20   (higher = slower; keep <= 8 if you can)
  latency/sample    : ~50 ms
  deploy weights    : client 3 KB / server 2 KB / eval keys 0.0 MB
  accuracy (quant)  : 0.965  (float 0.965 → 0.965)
  FHE == clear      : 3/3  (FHE reproduces the clear model exactly)
suggestions:
  - bit-width is 20 (>8) — lower n_bits / quantize more aggressively to cut latency ...
```

## 2. Bundle it for deployment (`veil package`)

```bash
veil package logistic_regression breast_cancer ./deploy
# -> ./deploy/client.zip (public, for clients) + ./deploy/server.zip (evaluation material)
```

## 3. Serve it (`veil serve` or Docker)

```bash
veil serve ./deploy --port 8000
# or, containerized:
docker build -t veil . && docker run -p 8000:8000 -v $(pwd)/deploy:/deploy veil
```

## 4. Call it privately (client SDK)

The client encrypts locally, sends ciphertext, and decrypts the response locally:

```python
from veil.client import VeilClient
c = VeilClient("http://localhost:8000")
label = c.predict_label(x)          # x: one feature vector; server never sees it in the clear
```

## 5. What can private inference actually do? (`veil bench`)

```bash
veil bench       # -> results/results.json + docs/benchmark.md (the honest leaderboard)
```

See [`benchmark.md`](benchmark.md) for reproducible numbers and the honest small-model ceiling.
