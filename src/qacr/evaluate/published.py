"""Compare our CRBench results with ChartFinder's published numbers (Wu et al., 2025).

    python -m qacr.evaluate.published results/crbench_lcft2/metrics.json zs_lcft2 zs_lcftnohn2

The paper reports precise (195 queries) and fuzzy (131) results separately; "overall" is their
query-weighted mean. ChartFinder's MRR stops at rank 10, so it is compared with our mrr@10.
There are no per-query results for ChartFinder, so these differences cannot be significance-tested.
"""
from __future__ import annotations

import argparse
import json

# ChartFinder (Long-CLIP-L fine-tuned), CRBench, in %: R@1, R@5, R@10, MRR@10, nDCG@10
CHARTFINDER = {
    "precise": {"n": 195, "recall@1": 47.18, "recall@5": 80.00, "recall@10": 84.10, "mrr@10": 61.23, "ndcg@10": 66.90},
    "fuzzy": {"n": 131, "recall@1": 41.98, "recall@5": 75.57, "recall@10": 80.15, "mrr@10": 55.31, "ndcg@10": 61.40},
}
METRICS = ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10")


def published(kind: str) -> dict:
    if kind != "overall":
        return CHARTFINDER[kind]
    p, f = CHARTFINDER["precise"], CHARTFINDER["fuzzy"]
    n = p["n"] + f["n"]
    return {m: (p[m] * p["n"] + f[m] * f["n"]) / n for m in METRICS}


def ours(entry: dict, kind: str) -> dict | None:
    m = entry["overall"] if kind == "overall" else entry.get("by_kind", {}).get(kind)
    return None if m is None or "mrr@10" not in m else {k: 100 * m[k] for k in METRICS}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics_json")
    p.add_argument("methods", nargs="+")
    args = p.parse_args(argv)
    data = json.loads(open(args.metrics_json).read())
    lines = ["| queries | system | " + " | ".join(METRICS) + " |", "|" + "---|" * (len(METRICS) + 2)]
    for kind in ("precise", "fuzzy", "overall"):
        ref = published(kind)
        lines.append(f"| {kind} | ChartFinder (published) | " + " | ".join(f"{ref[m]:.1f}" for m in METRICS) + " |")
        for method in args.methods:
            mine = ours(data[method], kind)
            if mine is None:
                lines.append(f"| {kind} | {method} | (re-run qacr.evaluate.run for mrr@10) |")
                continue
            cells = [f"{mine[m]:.1f} ({mine[m] - ref[m]:+.1f})" for m in METRICS]
            lines.append(f"| {kind} | {method} | " + " | ".join(cells) + " |")
    print("\n".join(lines))
    print("\n(+x.x) = difference from ChartFinder's published number, in points.")


if __name__ == "__main__":
    main()
