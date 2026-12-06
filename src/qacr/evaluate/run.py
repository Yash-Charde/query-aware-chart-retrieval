"""Evaluate baselines and trained checkpoints.

Examples:

    python -m qacr.evaluate.run \
        --checkpoints runs/*/best.pt

    python -m qacr.evaluate.run \
        --source chartqa \
        --split test \
        --set table_field=gold_table

CLIP semantic-only example:

    python -m qacr.evaluate.run \
        --source chartqa \
        --split test \
        --methods zs_desc \
        --name clip_b16_chartqa_test \
        --set \
            semantic_field=clip_image \
            query_embedding_field=clip_query

Zero-shot methods:

    zs_desc
    zs_table
    zs_equal
    zs_meta
    bm25_meta
    rrf

Results are written to:

    results/<name>/
"""

from __future__ import annotations

import csv
import json
import logging

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..config import (
    base_parser,
    load_config,
)
from ..data.store import (
    ChartStore,
    QuerySet,
)
from ..encode.bge import metadata_text
from ..io import (
    load_charts,
    load_text_cache,
    resolve_device,
)
from .metrics import (
    evaluate_rankings,
    mean_metrics,
    query_metrics,
    topk_from_scores,
)
from .scoring import (
    cosine_scorer,
    mixed_cosine_scorer,
    model_scorer,
    rrf_from_tops,
)


log = logging.getLogger(__name__)


ZERO_SHOT = [
    "zs_desc",
    "zs_table",
    "zs_equal",
    "zs_meta",
    "bm25_meta",
    "rrf",
]


def bm25_scorer(
    cfg,
    source,
    store: ChartStore,
    queries: QuerySet,
):
    """BM25 over chart metadata."""

    from rank_bm25 import BM25Okapi

    charts = {
        c["chart_id"]: c
        for c in load_charts(
            cfg,
            source,
        )
    }

    transcriptions = load_text_cache(
        cfg,
        source,
        "qwen_metadata",
        "text",
    )

    docs = [
        metadata_text(
            charts[cid],
            transcriptions.get(cid),
        ).lower().split()
        or ["<empty>"]
        for cid in store.ids
    ]

    bm25 = BM25Okapi(
        docs
    )

    def score_fn(
        s,
        e,
    ):
        import torch

        return torch.as_tensor(
            np.stack(
                [
                    bm25.get_scores(
                        t.lower().split()
                    )
                    for t
                    in queries.texts[s:e]
                ]
            )
        )

    return score_fn


def load_qtypes(
    path,
) -> dict[str, str]:
    """Load optional CRBench query-type annotations."""

    path = Path(
        path
    )

    if not path.exists():
        return {}

    with open(path) as f:

        return {
            r["query_id"]: r["qtype"]
            for r in csv.DictReader(f)
            if r.get("qtype")
        }


def group_eval(
    score_fn,
    queries: QuerySet,
    chunk: int = 256,
) -> list[dict | None]:
    """Evaluate look-alike candidate groups such as CRBench."""

    out: list[
        dict | None
    ] = []

    for s in range(
        0,
        len(queries),
        chunk,
    ):

        e = min(
            s + chunk,
            len(queries),
        )

        S = np.asarray(
            score_fn(
                s,
                e,
            )
        )

        for r, i in enumerate(
            range(
                s,
                e,
            )
        ):

            cands = (
                queries.candidates[i]
            )

            if not cands:

                out.append(
                    None
                )

                continue

            rel = (
                queries.relevance[i]
            )

            order = sorted(
                cands,
                key=lambda c: (
                    -float(
                        S[r, c]
                    ),
                    rel.get(
                        c,
                        0,
                    ) > 0,
                ),
            )

            m = query_metrics(
                order,
                rel,
                ks=(1,),
                ndcg_k=len(cands),
            )

            m["ndcg"] = m.pop(
                f"ndcg@{len(cands)}"
            )

            m["group_size"] = (
                len(cands)
            )

            out.append(
                m
            )

    return out


def grouped(
    per_query,
    keys,
):
    """Aggregate metrics by query kind/type."""

    groups = defaultdict(
        list
    )

    for q, k in zip(
        per_query,
        keys,
    ):

        if k:

            groups[k].append(
                q
            )

    return {
        k:
        mean_metrics(v)
        | {
            "n": len(v)
        }
        for k, v
        in sorted(
            groups.items()
        )
    }


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    parser = base_parser(
        "Evaluate retrieval methods"
    )

    parser.add_argument(
        "--source",
        default=None,
        help=(
            "defaults to "
            "sources.eval"
        ),
    )

    parser.add_argument(
        "--split",
        default=None,
        help=(
            "defaults to all charts "
            "of the source"
        ),
    )

    parser.add_argument(
        "--methods",
        nargs="*",
        default=ZERO_SHOT,
        help=(
            f"zero-shot methods "
            f"from {ZERO_SHOT}"
        ),
    )

    parser.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--name",
        default=None,
        help="results subfolder name",
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config,
        args.set,
    )

    source = (
        args.source
        or cfg.sources.eval
    )

    device = resolve_device(
        cfg.train.device
    )

    ks = cfg.eval.ks
    nk = cfg.eval.ndcg_k
    depth = cfg.eval.depth

    # ========================================================
    # Determine whether only the semantic representation
    # is required.
    #
    # Example:
    #
    # --methods zs_desc
    #
    # requires only:
    #
    # query embeddings
    # semantic chart embeddings
    #
    # Therefore DePlot/table embeddings are unnecessary.
    # ========================================================

    semantic_only = (
        bool(args.methods)
        and set(args.methods)
        == {"zs_desc"}
        and not args.checkpoints
    )

    if semantic_only:

        log.info(
            "Running semantic-only evaluation; "
            "table embeddings are not required."
        )

    # ========================================================
    # Load chart/query representations
    # ========================================================

    store = ChartStore(
        cfg,
        [source],
        args.split,
        table_field=cfg.get(
            "table_field",
            "table",
        ),
        semantic_only=semantic_only,
    )

    queries = QuerySet(
        cfg,
        [source],
        args.split,
        store,
    )

    log.info(
        "%s/%s: %d queries over %d charts",
        source,
        args.split,
        len(queries),
        len(store),
    )

    log.info(
        "query dim=%d | semantic dim=%d",
        queries.H.shape[1],
        store.H_sem.shape[1],
    )

    # ========================================================
    # Validate dimensions for semantic cosine similarity
    # ========================================================

    if (
        "zs_desc" in args.methods
        and queries.H.shape[1]
        != store.H_sem.shape[1]
    ):

        raise ValueError(
            "zs_desc requires query and semantic "
            "embeddings to have the same dimension. "
            f"query={queries.H.shape[1]}, "
            f"semantic={store.H_sem.shape[1]}"
        )

    qtypes = load_qtypes(
        cfg.eval.qtype_file
    )

    # method ->
    # (
    #   top rankings,
    #   alphas or None,
    #   group results or None
    # )

    runs = {}

    has_groups = any(
        c
        for c
        in queries.candidates
    )

    tops = {}

    # ========================================================
    # Zero-shot methods
    # ========================================================

    for m in args.methods:

        # ----------------------------------------------------
        # Semantic retrieval
        # ----------------------------------------------------

        if m == "zs_desc":

            fn = cosine_scorer(
                queries.H,
                store.H_sem,
            )

        # ----------------------------------------------------
        # Table retrieval
        # ----------------------------------------------------

        elif m == "zs_table":

            fn = cosine_scorer(
                queries.H,
                store.H_tab,
            )

        # ----------------------------------------------------
        # Equal semantic/table mixture
        # ----------------------------------------------------

        elif m == "zs_equal":

            fn = mixed_cosine_scorer(
                queries.H,
                store.H_sem,
                store.H_tab,
                0.5,
            )

        # ----------------------------------------------------
        # Metadata retrieval
        # ----------------------------------------------------

        elif m == "zs_meta":

            if not np.abs(
                store.H_meta
            ).sum():

                log.warning(
                    "no metadata vectors "
                    "for %s; skipping zs_meta",
                    source,
                )

                continue

            fn = cosine_scorer(
                queries.H,
                store.H_meta,
            )

        # ----------------------------------------------------
        # BM25 metadata
        # ----------------------------------------------------

        elif m == "bm25_meta":

            fn = bm25_scorer(
                cfg,
                source,
                store,
                queries,
            )

        # ----------------------------------------------------
        # Reciprocal-rank fusion
        # ----------------------------------------------------

        elif m == "rrf":

            for dep in (
                "zs_desc",
                "zs_table",
            ):

                if dep not in tops:

                    H = (
                        store.H_sem
                        if dep == "zs_desc"
                        else store.H_tab
                    )

                    tops[dep] = (
                        topk_from_scores(
                            cosine_scorer(
                                queries.H,
                                H,
                            ),
                            len(queries),
                            depth,
                        )
                    )

            fn = rrf_from_tops(
                [
                    tops["zs_desc"],
                    tops["zs_table"],
                ],
                len(store),
            )

        else:

            raise ValueError(
                f"unknown method {m}"
            )

        # ----------------------------------------------------
        # Retrieve top charts
        # ----------------------------------------------------

        tops[m] = topk_from_scores(
            fn,
            len(queries),
            depth,
        )

        runs[m] = (
            tops[m],
            None,
            (
                group_eval(
                    fn,
                    queries,
                )
                if has_groups
                else None
            ),
        )

    # ========================================================
    # Trained checkpoints
    # ========================================================

    if args.checkpoints:

        from ..train import (
            load_model,
        )

        for path in args.checkpoints:

            model, ckpt = (
                load_model(
                    path,
                    device,
                )
            )

            label = (
                Path(path)
                .parent
                .name
            )

            score_fn, alpha_fn = (
                model_scorer(
                    model,
                    queries.H,
                    store,
                    device,
                )
            )

            top = topk_from_scores(
                score_fn,
                len(queries),
                depth,
            )

            alphas = np.concatenate(
                [
                    alpha_fn(
                        s,
                        min(
                            s + 256,
                            len(queries),
                        ),
                        top,
                    )
                    for s
                    in range(
                        0,
                        len(queries),
                        256,
                    )
                ]
            )

            runs[label] = (
                top,
                alphas,
                (
                    group_eval(
                        score_fn,
                        queries,
                    )
                    if has_groups
                    else None
                ),
            )

    # ========================================================
    # Output directory
    # ========================================================

    out_dir = (
        Path(
            cfg.paths.results
        )
        / (
            args.name
            or (
                f"{source}"
                f"{'_' + args.split if args.split else ''}"
            )
        )
    )

    (
        out_dir
        / "per_query"
    ).mkdir(
        parents=True,
        exist_ok=True,
    )

    all_metrics = {}

    # ========================================================
    # Calculate metrics
    # ========================================================

    for method, (
        top,
        alphas,
        groups,
    ) in runs.items():

        overall, per_query = (
            evaluate_rankings(
                top,
                queries.relevance,
                ks,
                nk,
            )
        )

        kinds = grouped(
            per_query,
            queries.kinds,
        )

        types = grouped(
            per_query,
            [
                qtypes.get(q)
                for q
                in queries.ids
            ],
        )

        entry = {
            "overall": overall,
            "by_kind": kinds,
            "by_qtype": types,
        }

        # ----------------------------------------------------
        # Group metrics
        # ----------------------------------------------------

        if groups is not None:

            done = [
                g
                for g
                in groups
                if g
            ]

            entry["group"] = (
                mean_metrics(
                    done
                )
                | {
                    "n": len(done)
                }
            )

            entry[
                "group_by_kind"
            ] = grouped(
                [
                    g
                    for g
                    in groups
                    if g
                ],
                [
                    k
                    for g, k
                    in zip(
                        groups,
                        queries.kinds,
                    )
                    if g
                ],
            )

        # ----------------------------------------------------
        # Gate alpha metrics
        # ----------------------------------------------------

        if alphas is not None:

            entry["alpha_mean"] = (
                float(
                    alphas.mean()
                )
            )

            entry[
                "alpha_by_qtype"
            ] = {
                t:
                float(
                    np.mean(
                        [
                            a
                            for a, q
                            in zip(
                                alphas,
                                queries.ids,
                            )
                            if qtypes.get(q)
                            == t
                        ]
                    )
                )
                for t
                in sorted(
                    set(
                        qtypes.values()
                    )
                )
            }

        all_metrics[
            method
        ] = entry

        # ----------------------------------------------------
        # Per-query output
        # ----------------------------------------------------

        with open(
            out_dir
            / "per_query"
            / f"{method}.jsonl",
            "w",
        ) as f:

            for i, q in enumerate(
                per_query
            ):

                row = {
                    "query_id":
                        queries.ids[i],
                    "kind":
                        queries.kinds[i],
                    "qtype":
                        qtypes.get(
                            queries.ids[i]
                        ),
                    "top10":
                        [
                            store.ids[j]
                            for j
                            in top[i][:10]
                        ],
                    **q,
                }

                if alphas is not None:

                    row["alpha"] = (
                        float(
                            alphas[i]
                        )
                    )

                if (
                    groups is not None
                    and groups[i]
                    is not None
                ):

                    row[
                        "group_top1"
                    ] = groups[i][
                        "top1"
                    ]

                    row[
                        "group_mrr"
                    ] = groups[i][
                        "mrr"
                    ]

                f.write(
                    json.dumps(
                        row
                    )
                    + "\n"
                )

    # ========================================================
    # JSON output
    # ========================================================

    (
        out_dir
        / "metrics.json"
    ).write_text(
        json.dumps(
            all_metrics,
            indent=2,
        )
    )

    # ========================================================
    # Markdown summary
    # ========================================================

    cols = (
        [
            f"recall@{k}"
            for k
            in ks
        ]
        + [
            "mrr",
            f"ndcg@{nk}",
            "top1",
        ]
    )

    show_group = any(
        "group" in e
        for e
        in all_metrics.values()
    )

    extra = (
        ["group top1"]
        if show_group
        else []
    )

    lines = [
        "| method | "
        + " | ".join(
            cols + extra
        )
        + " | alpha |",
        "|"
        + "---|"
        * (
            len(cols)
            + len(extra)
            + 2
        ),
    ]

    for method, e in (
        all_metrics.items()
    ):

        vals = [
            f"{100 * e['overall'][c]:.1f}"
            for c
            in cols
        ]

        if show_group:

            vals.append(
                (
                    f"{100 * e['group']['top1']:.1f}"
                    if "group" in e
                    else "-"
                )
            )

        lines.append(
            f"| {method} | "
            f"{' | '.join(vals)} | "
            f"{e.get('alpha_mean', float('nan')):.2f} |"
        )

    if show_group:

        lines.append(
            "\n`group top1`: how often "
            "the correct chart ranks first "
            "among its look-alike charts."
        )

    summary = "\n".join(
        lines
    )

    (
        out_dir
        / "summary.md"
    ).write_text(
        summary + "\n"
    )

    print(
        summary
    )

    print(
        f"\nfull results -> "
        f"{out_dir}"
    )


if __name__ == "__main__":
    main()
