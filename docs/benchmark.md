# Veil Benchmark — deployable private (FHE) inference

_Reproducible reference for what FHE inference can actually deploy today. Generated 2026-07-07. All numbers from Concrete-ML's real client/server deployment flow on CPU._

| model | dataset | acc (float → FHE-quant) | FHE==clear | latency/sample | compile / keygen | client/server | eval keys |
|---|---|---|---|---|---|---|---|
| logistic_regression | breast_cancer | 0.965 → **0.965** | 5/5 | 44 ms | 0.4s / 0.0s | 3 / 2 KB | 0.0 MB |
| decision_tree | breast_cancer | 0.947 → **0.939** | 5/5 | 732 ms | 0.7s / 1.0s | 19 / 3 KB | 73.8 MB |
| random_forest | breast_cancer | 0.956 → **0.965** | 3/3 | 3772 ms | 0.7s / 1.0s | 19 / 5 KB | 73.7 MB |
| xgboost | breast_cancer | 0.956 → **0.965** | 3/3 | 3373 ms | 0.7s / 0.9s | 19 / 5 KB | 73.7 MB |
| mlp | digits | ❌ FHE compiler crashed / nonzero exit (-11 | — | — | — | — | — |

**How to read this.** `acc (float → FHE-quant)` is the plaintext baseline vs the quantized model that runs under FHE — the quantization is the accuracy cost, and it is usually small. `FHE==clear` confirms the encrypted run reproduces the clear-quantized model exactly (FHE is exact, not approximate). `latency/sample` is real homomorphic execution on one encrypted input, CPU. `eval keys` is what the client uploads once to the server.

**The honest frame.** FHE inference today is for **small models** — logistic regression, trees, small quantized nets — at sub-second-to-seconds latency on CPU. That is the deployable frontier; this table is meant to set real expectations, not sell magic.

_4/5 models compiled and ran end to end._