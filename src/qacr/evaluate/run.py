"""Evaluate baselines and trained checkpoints (Section 4 of the proposal).

    python -m qacr.evaluate.run --checkpoints runs/*/best.pt
    python -m qacr.evaluate.run --source chartqa --split test --set table_field=gold_table  # gold-table ablation

The semantic zero-shot method is named zs_<semantic_field>, for example
zs_desc for Qwen/BGE or zs_siglip2_image for direct SigLIP2 image vectors.
Each checkpoint is labelled by its gate (sem_only, table_only, fixed, global, query_gate, ...).

Writes results/<name>/summary.md, metrics.json and per_query/<method>.jsonl.
Metrics are broken down by query kind (CRBench precise/fuzzy) and by query type
if data/annotations/crbench_qtypes.csv exists (columns: query_id,qtype).
"""
from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import base_parser, load_config
from ..data.store import ChartStore, QuerySet
from ..encode.bge import metadata_text
from ..io import load_charts, load_text_cache, resolve_device
from .metrics import evaluate_rankings, mean_metrics, query_metrics, topk_from_scores
from .scoring import cosine_scorer, mixed_cosine_scorer, model_scorer, rrf_from_tops

log = logging.getLogger(__name__)
ZERO_SHOT = ["zs_desc", "zs_table", "zs_equal", "zs_meta", "bm25_meta", "rrf"]


def bm25_scorer(cfg, source, store: ChartStore, queries: QuerySet):
    from rank_bm25 import BM25Okapi

    charts = {c["chart_id"]: c for c in load_charts(cfg, source)}
    transcriptions = load_text_cache(cfg, source, "qwen_metadata", "text")
    docs = [metadata_text(charts[cid], transcriptions.get(cid)).lower().split() or ["<empty>"] for cid in store.ids]
    bm25 = BM25Okapi(docs)

    def score_fn(s, e):
        import torch
        return torch.as_tensor(np.stack([bm25.get_scores(t.lower().split()) for t in queries.texts[s:e]]))
    return score_fn


def load_qtypes(path) -> dict[str, str]:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path) as f:
        return {r["query_id"]: r["qtype"] for r in csv.DictReader(f) if r.get("qtype")}


def group_eval(score_fn, queries: QuerySet, chunk: int = 256) -> list[dict | None]:
    """Rank each query's 5 look-alike charts (CRBench groups) by the method's scores.

    Ties are broken against the relevant chart, so a method that scores every
    candidate the same cannot win just because the target happens to come first.
    """
    out: list[dict | None] = []
    for s in range(0, len(queries), chunk):
        e = min(s + chunk, len(queries))
        S = np.asarray(score_fn(s, e))
        for r, i in enumerate(range(s, e)):
            cands = queries.candidates[i]
            if not cands:
                out.append(None)
                continue
            rel = queries.relevance[i]
            order = sorted(cands, key=lambda c: (-float(S[r, c]), rel.get(c, 0) > 0))
            m = query_metrics(order, rel, ks=(1,), ndcg_k=len(cands))
            # groups can hold 4-6 distinct charts, so use one name for nDCG over the whole group
            m["ndcg"] = m.pop(f"ndcg@{len(cands)}")
            m["group_size"] = len(cands)
            out.append(m)
    return out


def grouped(per_query, keys):
    groups = defaultdict(list)
    for q, k in zip(per_query, keys):
        if k:
            groups[k].append(q)
    return {k: mean_metrics(v) | {"n": len(v)} for k, v in sorted(groups.items())}


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Evaluate retrieval methods")
    parser.add_argument("--source", default=None, help="defaults to sources.eval (crbench)")
    parser.add_argument("--split", default=None, help="defaults to all charts of the source")
    parser.add_argument("--methods", nargs="*", default=ZERO_SHOT, help=f"zero-shot methods from {ZERO_SHOT}")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--name", default=None, help="results subfolder name")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    semantic_field = cfg.get("semantic_field", "desc")
    semantic_method = f"zs_{semantic_field}"
    methods = [semantic_method if method == "zs_desc" else method
               for method in args.methods]

    source = args.source or cfg.sources.eval
    device = resolve_device(cfg.train.device)
    ks, nk, depth = cfg.eval.ks, cfg.eval.ndcg_k, cfg.eval.depth

    store = ChartStore(cfg, [source], args.split, table_field=cfg.get("table_field", "table"))
    queries = QuerySet(cfg, [source], args.split, store)
    log.info("%s: %d queries over %d charts", source, len(queries), len(store))
    qtypes = load_qtypes(cfg.eval.qtype_file)

    runs = {}  # method -> (top, alphas or None, group results or None)
    has_groups = any(c for c in queries.candidates)
    tops = {}
    for m in methods:
        if m == semantic_method:
            fn = cosine_scorer(queries.H, store.H_sem)
        elif m == "zs_table":
            fn = cosine_scorer(queries.H, store.H_tab)
        elif m == "zs_equal":
            fn = mixed_cosine_scorer(queries.H, store.H_sem, store.H_tab, 0.5)
        elif m == "zs_meta":
            if not np.abs(store.H_meta).sum():
                log.warning("no metadata vectors for %s; skipping zs_meta", source)
                continue
            fn = cosine_scorer(queries.H, store.H_meta)
        elif m == "bm25_meta":
            fn = bm25_scorer(cfg, source, store, queries)
        elif m == "rrf":
            for dep in (semantic_method, "zs_table"):
                if dep not in tops:
                    H = store.H_sem if dep == semantic_method else store.H_tab
                    tops[dep] = topk_from_scores(cosine_scorer(queries.H, H), len(queries), depth)
            fn = rrf_from_tops([tops[semantic_method], tops["zs_table"]], len(store))
        else:
            raise ValueError(f"unknown method {m}")
        tops[m] = topk_from_scores(fn, len(queries), depth)
        runs[m] = (tops[m], None, group_eval(fn, queries) if has_groups else None)

    if args.checkpoints:
        from ..train import load_model
        for path in args.checkpoints:
            model, ckpt = load_model(path, device)
            label = Path(path).parent.name
            score_fn, alpha_fn = model_scorer(model, queries.H, store, device)
            top = topk_from_scores(score_fn, len(queries), depth)
            alphas = np.concatenate([alpha_fn(s, min(s + 256, len(queries)), top)
                                     for s in range(0, len(queries), 256)])
            runs[label] = (top, alphas, group_eval(score_fn, queries) if has_groups else None)

    out_dir = Path(cfg.paths.results) / (args.name or f"{source}{'_' + args.split if args.split else ''}")
    (out_dir / "per_query").mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for method, (top, alphas, groups) in runs.items():
        overall, per_query = evaluate_rankings(top, queries.relevance, ks, nk)
        kinds = grouped(per_query, queries.kinds)
        types = grouped(per_query, [qtypes.get(q) for q in queries.ids])
        entry = {"overall": overall, "by_kind": kinds, "by_qtype": types}
        if groups is not None:
            done = [g for g in groups if g]
            entry["group"] = mean_metrics(done) | {"n": len(done)}
            entry["group_by_kind"] = grouped([g for g in groups if g], [k for g, k in zip(groups, queries.kinds) if g])
        if alphas is not None:
            entry["alpha_mean"] = float(alphas.mean())
            entry["alpha_by_qtype"] = {t: float(np.mean([a for a, q in zip(alphas, queries.ids) if qtypes.get(q) == t]))
                                       for t in sorted(set(qtypes.values()))}
        all_metrics[method] = entry
        with open(out_dir / "per_query" / f"{method}.jsonl", "w") as f:
            for i, q in enumerate(per_query):
                row = {"query_id": queries.ids[i], "kind": queries.kinds[i], "qtype": qtypes.get(queries.ids[i]),
                       "top10": [store.ids[j] for j in top[i][:10]], **q}
                if alphas is not None:
                    row["alpha"] = float(alphas[i])
                if groups is not None and groups[i] is not None:
                    row["group_top1"] = groups[i]["top1"]
                    row["group_mrr"] = groups[i]["mrr"]
                f.write(json.dumps(row) + "\n")

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    cols = [f"recall@{k}" for k in ks] + ["mrr", f"ndcg@{nk}", "top1"]
    show_group = any("group" in e for e in all_metrics.values())
    extra = ["group top1"] if show_group else []
    lines = ["| method | " + " | ".join(cols + extra) + " | alpha |", "|" + "---|" * (len(cols) + len(extra) + 2)]
    for method, e in all_metrics.items():
        vals = [f"{100 * e['overall'][c]:.1f}" for c in cols]
        if show_group:
            vals.append(f"{100 * e['group']['top1']:.1f}" if "group" in e else "-")
        lines.append(f"| {method} | {' | '.join(vals)} | {e.get('alpha_mean', float('nan')):.2f} |")
    if show_group:
        lines.append("\n`group top1`: how often the correct chart ranks first among its 5 look-alike charts "
                     "(chance = 20%).")
    summary = "\n".join(lines)
    (out_dir / "summary.md").write_text(summary + "\n")
    print(summary)
    print(f"\nfull results -> {out_dir}")


if __name__ == "__main__":
    main()
