# Stage 0 — Landscape Validation & Baseline (the honesty gate)

**Verdict: GREEN-LIGHT, with a narrowing.** The "deployable private inference" niche is genuinely
under-tooled. Lead with the **benchmark**; the **profiler** is the clearest greenfield; the **serving
layer wraps** existing Concrete-ML primitives rather than reinventing them.

## What we checked (with sources)

**1. Concrete-ML's deployment API — exists, but low-level / DIY.**
Concrete-ML ships `FHEModelDev` / `FHEModelClient` / `FHEModelServer`: dev serializes the circuit +
crypto params into `client.zip` / `server.zip`; the client generates keys, encrypts, decrypts; the server
runs the circuit on ciphertext. So the *primitives* are real — but you are handed zip files and left to
build the actual service (HTTP, key/session management, deployment) yourself. Zama has a one-off AWS
SageMaker example, **not a reusable serving toolkit**.
- https://docs.zama.org/concrete-ml/guides/client_server
- https://github.com/zama-ai/concrete-ml/blob/release/1.9.x/docs/advanced_examples/ClientServer.ipynb
- https://aws.amazon.com/blogs/machine-learning/end-to-end-encrypted-ml-inference-with-amazon-sagemaker-ai-and-fhe/

**2. FHE-readiness profiler — none found.** No tool answers "will my model compile to FHE, and at what
accuracy/latency/key-size cost?" up front. Today this is trial-and-error. **Greenfield.**

**3. Benchmark — the practitioner-facing, reproducible one is open.** `FHEBench` benchmarks crypto
*schemes* (BGV/BFV/CKKS/TFHE), not deployable model inference. The strong recent results (HyPHEN ResNet,
Orion YOLO, EncryptedLLM GPT-2) are **academic, GPU-accelerated, non-reproducible-as-a-toolkit**. There is
**no centralized reproducible "what can Concrete-ML actually deploy today" leaderboard.** This is the wedge.
- https://arxiv.org/abs/2203.00728 (FHEBench — schemes, not deployment)
- https://openreview.net/forum?id=PGNff6H1TV (EncryptedLLM — academic/GPU)

**4. Honest capability ceiling (frames expectations).** CPU + TFHE (Concrete-ML) = **small models**
(logistic regression, trees/XGBoost, small quantized MLP/CNN) at sub-second–seconds/inference. Big
models (ResNet/GPT) need GPU + research code and run in tens of seconds–minutes. The product's honesty
IS the value: "here's the real frontier of *deployable* private inference," not "private GPT-4."

**5. Env constraint confirmed:** Concrete-ML needs Python < 3.13 (we use a 3.11 venv).

## Baseline reproduced (`stage0_baseline.py`)

The full deployment flow, end to end, on breast-cancer logistic regression (Concrete-ML 1.9.0):

| compile | keygen | inference | client.zip | server.zip | FHE==clear |
|--:|--:|--:|--:|--:|--:|
| 0.5s | ~0s | **37 ms/sample** | 3 KB | 2 KB | **5/5** |

The client/server primitives work. These become the first row of the Stage 1 benchmark and the substrate
of the Stage 3 serving layer.

## Decision → Stage 1

Proceed. Narrowing baked in:
- **Benchmark first** (adoption wedge; nobody has the reproducible practitioner reference).
- **Profiler** is the clearest greenfield DX win.
- **Serving layer WRAPS** `FHEModelDev/Client/Server` into a real API — thin, reusable, not a fork.
- Keep everything **honest about the small-model ceiling** — that framing is the contribution.
