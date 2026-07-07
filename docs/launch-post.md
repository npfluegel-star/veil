# Veil: what private (FHE) inference can *actually* deploy today

_Draft launch post — for HN / the Zama community / a blog. Unpublished; edit freely._

Fully homomorphic encryption lets a server run a model on data it can never read. The demos are
magical. But try to actually **deploy** one and you fall off a cliff: will your model even compile?
What's the accuracy hit? How slow is it really? How do you serve it? There's no straight answer,
because the tooling stops at "here's a compiled circuit" and the benchmarks are academic papers
measuring GPU runs of ResNet, not "what can I ship on a CPU next week."

**Veil** is the missing layer: **profile → serve → benchmark** on top of Zama's Concrete-ML. No
hand-rolled crypto — the FHE is all Concrete-ML. Veil is the honest glue and the honest numbers.

## The honest numbers (reproducible: `veil bench`)

| model | accuracy (float → FHE) | FHE == clear | latency / sample | eval keys |
|---|---|---|---|---|
| logistic regression | 0.965 → 0.965 | ✅ | ~44 ms | ~0 MB |
| decision tree | 0.947 → 0.939 | ✅ | ~0.7 s | 74 MB |
| random forest | 0.956 → 0.965 | ✅ | ~3.8 s | 74 MB |
| XGBoost | 0.956 → 0.965 | ✅ | ~3.4 s | 74 MB |
| 10-class MLP | — | — | **crashes the compiler** | — |

Things you only learn by shipping:
- **FHE is exact.** The encrypted run reproduces the clear model bit for bit — it's not a lossy
  approximation. The only accuracy cost is quantization, and it's small (often zero).
- **Latency spans 44 ms to ~4 s** from linear models to tree ensembles.
- **Tree ensembles need ~74 MB of evaluation keys** — the client uploads that once. Linear models
  need ~nothing. Nobody tells you this up front.
- **A 10-class quantized neural net crashes the Concrete compiler** (SIGSEGV) today. Veil records it
  as data instead of dying — the harness runs each model in an isolated process.

## What Veil gives you

```bash
veil profile logistic_regression breast_cancer   # will it compile, and at what cost?
veil package logistic_regression breast_cancer ./deploy
veil attest ./deploy --author you                # sign a model-integrity manifest
veil serve ./deploy                              # a private-inference API; server sees only ciphertext
```
```python
from veil.client import VeilClient
VeilClient("http://host:8000", author_pubkey="…").predict_label(x)   # encrypt locally, verify the model
```

## The honest frame

FHE inference today is for **small models** at sub-second-to-seconds latency on CPU. Veil makes
*that* deployable — it is not private GPT-4, and pretending otherwise helps no one. The point is to
set real expectations and remove the deployment tax.

## Where this points

FHE hides your data. It doesn't prove the server ran the *right* computation — a malicious server
could run a different circuit on your ciphertext. Veil's attestation raises the bar (you verify the
committed model's params), but proving the *execution* is **verifiable confidential inference** —
privacy **and** proven-correct execution — which is still an open frontier. That's the mountain.

Repo: `github.com/npfluegel-star/veil`. Numbers are reproducible. Contributions and honest data welcome.
