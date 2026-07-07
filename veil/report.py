"""Render benchmark results (results/results.json) into an honest leaderboard (docs/benchmark.md).

This page is the adoption wedge: the reproducible, practitioner-facing reference for what private
(FHE) inference can actually do today. It states the accuracy cost, the latency, and the deployment
weights plainly — including models that fail to compile.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _fmt(r):
    if not r["ok"]:
        return (f"| {r['model']} | {r['dataset']} | ❌ {r['error'][:40]} | — | — | — | — | — |")
    return (f"| {r['model']} | {r['dataset']} | {r['float_acc']:.3f} → **{r['quantized_acc']:.3f}** | "
            f"{r['fhe_matches_clear']} | {r['inference_ms']:.0f} ms | {r['compile_s']:.1f}s / {r['keygen_s']:.1f}s | "
            f"{r['client_kb']:.0f} / {r['server_kb']:.0f} KB | {r['evalkey_mb']:.1f} MB |")


def render(results, stamp):
    ok = [r for r in results if r["ok"]]
    lines = [
        "# Veil Benchmark — deployable private (FHE) inference",
        "",
        f"_Reproducible reference for what FHE inference can actually deploy today. "
        f"Generated {stamp}. All numbers from Concrete-ML's real client/server deployment flow on CPU._",
        "",
        "| model | dataset | acc (float → FHE-quant) | FHE==clear | latency/sample | compile / keygen | client/server | eval keys |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines += [_fmt(r) for r in results]
    lines += [
        "",
        "**How to read this.** `acc (float → FHE-quant)` is the plaintext baseline vs the quantized model "
        "that runs under FHE — the quantization is the accuracy cost, and it is usually small. `FHE==clear` "
        "confirms the encrypted run reproduces the clear-quantized model exactly (FHE is exact, not "
        "approximate). `latency/sample` is real homomorphic execution on one encrypted input, CPU. "
        "`eval keys` is what the client uploads once to the server.",
        "",
        "**The honest frame.** FHE inference today is for **small models** — logistic regression, trees, "
        "small quantized nets — at sub-second-to-seconds latency on CPU. That is the deployable frontier; "
        "this table is meant to set real expectations, not sell magic.",
        "",
        f"_{len(ok)}/{len(results)} models compiled and ran end to end._",
    ]
    return "\n".join(lines)


def main():
    root = Path(__file__).resolve().parents[1]
    results = json.loads((root / "results" / "results.json").read_text())
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "benchmark.md").write_text(render(results, stamp))
    print(f"wrote {root/'docs'/'benchmark.md'}")


if __name__ == "__main__":
    main()
