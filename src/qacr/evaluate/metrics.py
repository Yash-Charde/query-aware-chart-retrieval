"""Ranking metrics: Recall@K, Precision@K, MRR (to the ranked depth and cut at 10), nDCG@K, Top-1 accuracy."""
from __future__ import annotations

import math

import numpy as np


def query_metrics(ranked: list[int], relevance: dict[int, float], ks=(1, 5, 10), ndcg_k=10) -> dict:
    """Metrics for one query.

    ranked: chart indices in ranked order (top first), possibly truncated.
    relevance: {chart index: grade > 0}. Binary relevance uses grade 1.
    Recall@K = relevant found in top K / all relevant. With one relevant chart
    this is the hit rate. MRR is 0 if no relevant chart is within the ranked depth.
    """
    rel_set = {i for i, g in relevance.items() if g > 0}
    out = {}
    for k in ks:
        hits = sum(1 for i in ranked[:k] if i in rel_set)
        out[f"recall@{k}"] = hits / len(rel_set) if rel_set else 0.0
        out[f"precision@{k}"] = hits / k
    first = next((r for r, i in enumerate(ranked, start=1) if i in rel_set), None)
    out["mrr"] = 1.0 / first if first else 0.0
    out["mrr@10"] = 1.0 / first if first and first <= 10 else 0.0   # as ChartFinder reports MRR
    out["top1"] = float(bool(ranked) and ranked[0] in rel_set)
    dcg = sum(relevance.get(i, 0.0) / math.log2(r + 1) for r, i in enumerate(ranked[:ndcg_k], start=1))
    ideal = sorted((g for g in relevance.values() if g > 0), reverse=True)[:ndcg_k]
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
    out[f"ndcg@{ndcg_k}"] = dcg / idcg if idcg > 0 else 0.0
    return out


def mean_metrics(per_query: list[dict]) -> dict:
    if not per_query:
        return {}
    keys = [k for k, v in per_query[0].items() if isinstance(v, (int, float))]
    keys = [k for k in keys if all(k in q for q in per_query)]  # only metrics every query has
    return {k: float(np.mean([q[k] for q in per_query])) for k in keys}


def topk_from_scores(score_fn, n_queries: int, depth: int, chunk: int = 256):
    """Run score_fn(start, end) -> (b, N) numpy/torch scores in chunks; return top-depth indices."""
    import torch

    tops = []
    for s in range(0, n_queries, chunk):
        scores = score_fn(s, min(s + chunk, n_queries))
        scores = torch.as_tensor(scores)
        k = min(depth, scores.shape[1])
        tops.append(torch.topk(scores, k, dim=1).indices.cpu().numpy())
    return np.concatenate(tops) if tops else np.zeros((0, depth), dtype=int)


def evaluate_rankings(top: np.ndarray, relevance: list[dict], ks=(1, 5, 10), ndcg_k=10):
    per_query = [query_metrics(list(row), rel, ks, ndcg_k) for row, rel in zip(top, relevance)]
    return mean_metrics(per_query), per_query
