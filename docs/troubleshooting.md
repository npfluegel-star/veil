# Troubleshooting deployable FHE inference

Real problems we hit shipping Concrete-ML models, and the fixes — the kind of thing that isn't
written down anywhere and makes people give up.

## Neural-net models crash the FHE compiler (SIGSEGV in `libomp`)

**Symptom.** Compiling or running a `NeuralNetClassifier` (or any torch-backed model) crashes hard —
`PLEASE submit a bug report to llvm/llvm-project`, with a stack in `libomp.dylib` (`kmp_flag_64::wait`,
`__kmp_fork_barrier`). Tree and linear models are fine.

**Cause.** torch and Concrete's MLIR compiler each load their **own OpenMP runtime**. With both loaded
(which happens for NN models), the duplicate runtime segfaults in an OpenMP barrier. This is the
classic "multiple OpenMP runtimes" problem — it just happens to be invisible until an NN.

**Fix.**
```bash
export KMP_DUPLICATE_LIB_OK=TRUE   # allow the duplicate runtime
export OMP_NUM_THREADS=1           # single-thread the NN path (the barrier crash needs >1 thread)
```
Veil sets `KMP_DUPLICATE_LIB_OK=TRUE` automatically on import, and single-threads NN cases in `veil
bench` / `veil profile`. With this, a quantized NN deploys reliably (e.g. binary NN: ~94% accuracy,
~0.6–1.4 s/sample, bit-width 7). Non-NN models keep full threading (and full speed).

## Tree ensembles need huge evaluation keys

A random forest / XGBoost needs ~74 MB of evaluation keys; a logistic regression needs ~0. The client
uploads eval keys once per session — budget for it. `veil profile` reports the size before you deploy.

## The FHE circuit input is one sample at a time

The compiled deployment circuit expects shape `(1, n_features)`, not a batch. Encrypt/serve per sample
(Veil's client does this for you). Batch throughput = parallelize across requests, not within one.

## `veil serve` returns 404 for `/client.zip`

You're probably hitting a **different service** on that port. The default is 8000; if it's taken, pick
another (`--port`) — a stale/foreign server will answer `/health` but 404 the rest.
```
