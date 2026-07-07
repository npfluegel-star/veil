# Veil Benchmark — deployable private (FHE) inference

_Reproducible reference for what FHE inference can actually deploy today. Generated 2026-07-07. All numbers from Concrete-ML's real client/server deployment flow on CPU._

| model | dataset | acc (float → FHE-quant) | FHE==clear | latency/sample | compile / keygen | client/server | eval keys |
|---|---|---|---|---|---|---|---|
| logistic_regression | breast_cancer | 0.965 → **0.965** | 5/5 | 50 ms | 0.4s / 0.0s | 3 / 2 KB | 0.0 MB |
| decision_tree | breast_cancer | 0.947 → **0.939** | 5/5 | 716 ms | 0.6s / 1.7s | 19 / 3 KB | 73.8 MB |
| random_forest | breast_cancer | 0.965 → **0.974** | 3/3 | 3716 ms | 0.7s / 0.9s | 19 / 5 KB | 73.7 MB |
| xgboost | breast_cancer | 0.956 → **0.965** | 3/3 | 2858 ms | 0.7s / 0.9s | 19 / 5 KB | 73.7 MB |
| mlp | breast_cancer | 0.974 → **0.947** | 3/3 | 1609 ms | 0.4s / 0.6s | 3 / 3 KB | 60.1 MB |
| mlp | digits | 0.978 → **0.956** | 3/3 | 3199 ms | 0.6s / 1.2s | 3 / 4 KB | 112.3 MB |

**How to read this.** `acc (float → FHE-quant)` is the plaintext baseline vs the quantized model that runs under FHE — the quantization is the accuracy cost, and it is usually small. `FHE==clear` confirms the encrypted run reproduces the clear-quantized model exactly (FHE is exact, not approximate). `latency/sample` is real homomorphic execution on one encrypted input, CPU. `eval keys` is what the client uploads once to the server.

**The honest frame.** FHE inference today is for **small models** — logistic regression, trees, small quantized nets — at sub-second-to-seconds latency on CPU. That is the deployable frontier; this table is meant to set real expectations, not sell magic.

_6/6 models compiled and ran end to end._