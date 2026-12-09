"""Paired bootstrap test between two methods' per-query results.

    python -m qacr.evaluate.significance results/crbench/per_query/query_gate.jsonl \
        results/crbench/per_query/global.jsonl --metric ndcg@10
    python -m qacr.evaluate.significance A.jsonl B.jsonl --metric ndcg@10 --kind fuzzy   # one query kind
"""
from __future__ import annotations

import argparse

import numpy as np

from ..io import read_jsonl


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10000, seed: int = 0) -> dict:
    """p-value = share of resamples where A is not better than B (one-sided)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    idx = rng.integers(0, len(diff), size=(n, len(diff)))
    means = diff[idx].mean(axis=1)
    return {"mean_diff": float(diff.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p_value": float((means <= 0).mean())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--metric", default="ndcg@10")
    p.add_argument("--n", type=int, default=10000)
    p.add_argument("--kind", default=None, help="only queries of this kind (CRBench: precise | fuzzy)")
    args = p.parse_args()
    keep = (lambda r: True) if args.kind is None else (lambda r: r.get("kind") == args.kind)
    ra = {r["query_id"]: r[args.metric] for r in read_jsonl(args.a) if keep(r)}
    rb = {r["query_id"]: r[args.metric] for r in read_jsonl(args.b) if keep(r)}
    common = sorted(set(ra) & set(rb))
    res = paired_bootstrap(np.array([ra[q] for q in common]), np.array([rb[q] for q in common]), args.n)
    print(f"{args.metric} on {len(common)} queries: A - B = {res['mean_diff']:.4f}, "
          f"95% CI [{res['ci95'][0]:.4f}, {res['ci95'][1]:.4f}], p = {res['p_value']:.4f}")


if __name__ == "__main__":
    main()
