import json
import pickle
from pathlib import Path

import numpy as np


EMB = Path("cache/crbench/emb")
QUERIES = Path("data/processed/crbench/queries.jsonl")
GATE_DIR = Path("runs/lc_desc_gate")
OUT_DIR = Path("results/crbench_lc_desc_gate")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_jsonl(path):
    with open(path) as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def normalize(x):
    x = x.astype(np.float32)

    return x / np.maximum(
        np.linalg.norm(
            x,
            axis=1,
            keepdims=True,
        ),
        1e-12,
    )


def zscore(x):
    x = np.asarray(
        x,
        dtype=np.float32,
    )

    return (
        x - x.mean()
    ) / (
        x.std() + 1e-8
    )


def metrics(ranks):
    ranks = np.asarray(ranks)

    return {
        "n": len(ranks),
        "r1": float(np.mean(ranks <= 1)),
        "r5": float(np.mean(ranks <= 5)),
        "r10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def show(name, ranks):
    m = metrics(ranks)

    print()
    print(name)
    print("-" * len(name))
    print("Queries:", m["n"])
    print(f"R@1:  {100*m['r1']:.2f}")
    print(f"R@5:  {100*m['r5']:.2f}")
    print(f"R@10: {100*m['r10']:.2f}")
    print(f"MRR:  {100*m['mrr']:.2f}")

    return m


def main():

    # ==================================================
    # Load frozen gate
    # ==================================================

    metadata = load_json(
        GATE_DIR / "metadata.json"
    )

    with open(
        GATE_DIR / "gate.pkl",
        "rb",
    ) as f:
        gate = pickle.load(f)

    top_k = int(
        metadata["top_k"]
    )

    alpha = float(
        metadata["rerank_alpha"]
    )

    threshold = float(
        metadata["threshold"]
    )

    feature_names = metadata[
        "features"
    ]

    print("=" * 55)
    print("FROZEN LC + DESCRIPTION + DEPLOT GATE")
    print("=" * 55)

    print("Top-K:", top_k)
    print("Rerank alpha:", alpha)
    print("Gate threshold:", threshold)
    print(
        "Validation cross-source AUC:",
        metadata["cross_source_auc"],
    )

    # ==================================================
    # Long-CLIP
    # ==================================================

    lc_image = normalize(
        np.load(
            EMB / "lc_image.npy"
        )
    )

    lc_query = normalize(
        np.load(
            EMB / "lc_query.npy"
        )
    )

    lc_image_ids = load_json(
        EMB / "lc_image.ids.json"
    )

    lc_query_ids = load_json(
        EMB / "lc_query.ids.json"
    )

    # ==================================================
    # Description / BGE
    # ==================================================

    desc = normalize(
        np.load(
            EMB / "desc.npy"
        )
    )

    desc_ids = load_json(
        EMB / "desc.ids.json"
    )

    bge_query = normalize(
        np.load(
            EMB / "query.npy"
        )
    )

    bge_query_ids = load_json(
        EMB / "query.ids.json"
    )

    # ==================================================
    # DePlot
    # ==================================================

    table = normalize(
        np.load(
            EMB / "table.npy"
        )
    )

    table_ids = load_json(
        EMB / "table.ids.json"
    )

    # ==================================================
    # Maps
    # ==================================================

    lc_chart_index = {
        cid: i
        for i, cid in enumerate(
            lc_image_ids
        )
    }

    desc_chart_index = {
        cid: i
        for i, cid in enumerate(
            desc_ids
        )
    }

    table_index = {
        cid: i
        for i, cid in enumerate(
            table_ids
        )
    }

    lc_query_index = {
        qid: i
        for i, qid in enumerate(
            lc_query_ids
        )
    }

    bge_query_index = {
        qid: i
        for i, qid in enumerate(
            bge_query_ids
        )
    }

    # ==================================================
    # Align semantic chart universe
    # ==================================================

    chart_ids = [
        cid
        for cid in lc_image_ids
        if cid in desc_chart_index
    ]

    aligned_lc = lc_image[
        np.asarray(
            [
                lc_chart_index[cid]
                for cid in chart_ids
            ]
        )
    ]

    aligned_desc = desc[
        np.asarray(
            [
                desc_chart_index[cid]
                for cid in chart_ids
            ]
        )
    ]

    chart_index = {
        cid: i
        for i, cid in enumerate(
            chart_ids
        )
    }

    queries = load_jsonl(
        QUERIES
    )

    print()
    print(
        "Aligned charts:",
        len(chart_ids),
    )

    print(
        "CRBench queries:",
        len(queries),
    )

    # ==================================================
    # Results
    # ==================================================

    baseline_ranks = []
    gated_ranks = []

    selected = 0
    helped = 0
    hurt = 0
    unchanged = 0

    per_query = []

    # ==================================================
    # Evaluate
    # ==================================================

    for number, q in enumerate(
        queries,
        start=1,
    ):

        qid = q["query_id"]

        if (
            qid not in lc_query_index
            or qid not in bge_query_index
        ):
            continue

        positives = [
            cid
            for cid in q["positives"]
            if cid in chart_index
        ]

        if not positives:
            continue

        positive_indices = [
            chart_index[cid]
            for cid in positives
        ]

        lc_q = lc_query[
            lc_query_index[qid]
        ]

        bge_q = bge_query[
            bge_query_index[qid]
        ]

        # ==============================================
        # Strong semantic retrieval
        # ==============================================

        lc_scores = (
            aligned_lc @ lc_q
        )

        desc_scores = (
            aligned_desc @ bge_q
        )

        semantic_scores = (
            0.5 * zscore(lc_scores)
            + 0.5 * zscore(desc_scores)
        )

        best_positive = max(
            semantic_scores[i]
            for i in positive_indices
        )

        baseline_rank = (
            1
            + int(
                np.sum(
                    semantic_scores
                    > best_positive
                )
            )
        )

        baseline_ranks.append(
            baseline_rank
        )

        # ==============================================
        # Top-K candidates
        # ==============================================

        candidate_indices = (
            np.argpartition(
                semantic_scores,
                -top_k,
            )[-top_k:]
        )

        candidate_indices = (
            candidate_indices[
                np.argsort(
                    -semantic_scores[
                        candidate_indices
                    ]
                )
            ]
        )

        candidate_ids = [
            chart_ids[i]
            for i in candidate_indices
        ]

        candidate_semantic = (
            semantic_scores[
                candidate_indices
            ].astype(np.float32)
        )

        # ==============================================
        # Table scores
        # ==============================================

        table_scores = []
        coverage = []

        for cid in candidate_ids:

            if cid in table_index:

                table_scores.append(
                    float(
                        table[
                            table_index[cid]
                        ]
                        @ bge_q
                    )
                )

                coverage.append(True)

            else:

                table_scores.append(
                    np.nan
                )

                coverage.append(False)

        table_scores = np.asarray(
            table_scores,
            dtype=np.float32,
        )

        coverage = np.asarray(
            coverage,
            dtype=bool,
        )

        if coverage.any():

            neutral = float(
                np.nanmean(
                    table_scores
                )
            )

            table_scores = np.where(
                np.isnan(table_scores),
                neutral,
                table_scores,
            )

        else:

            table_scores = np.zeros(
                top_k,
                dtype=np.float32,
            )

        # ==============================================
        # Gate features
        # ==============================================

        table_order = np.argsort(
            -table_scores
        )

        feature_dict = {
            "semantic_top_score":
                float(
                    candidate_semantic[0]
                ),

            "semantic_margin_12":
                float(
                    candidate_semantic[0]
                    - candidate_semantic[1]
                ),

            "semantic_margin_15":
                float(
                    candidate_semantic[0]
                    - candidate_semantic[4]
                ),

            "semantic_std":
                float(
                    candidate_semantic.std()
                ),

            "table_top_score":
                float(
                    table_scores[
                        table_order[0]
                    ]
                ),

            "table_margin_12":
                float(
                    table_scores[
                        table_order[0]
                    ]
                    - table_scores[
                        table_order[1]
                    ]
                ),

            "table_std":
                float(
                    table_scores.std()
                ),

            "agreement":
                int(
                    table_order[0] == 0
                ),

            "table_coverage":
                float(
                    coverage.mean()
                ),
        }

        X = np.asarray(
            [
                feature_dict[name]
                for name in feature_names
            ],
            dtype=np.float32,
        ).reshape(1, -1)

        probability = float(
            gate.predict_proba(
                X
            )[0, 1]
        )

        use_table = (
            probability >= threshold
        )

        # ==============================================
        # Fixed DePlot reranking
        # ==============================================

        semantic_z = zscore(
            candidate_semantic
        )

        table_z = zscore(
            table_scores
        )

        fused = (
            alpha * semantic_z
            + (
                1.0 - alpha
            ) * table_z
        )

        order = np.argsort(
            -fused
        )

        reranked_ids = [
            candidate_ids[i]
            for i in order
        ]

        positive_set = set(
            positives
        )

        local_rank = None

        for rank, cid in enumerate(
            reranked_ids,
            start=1,
        ):

            if cid in positive_set:

                local_rank = rank
                break

        if local_rank is None:

            reranked_rank = (
                baseline_rank
            )

        else:

            reranked_rank = (
                local_rank
            )

        # ==============================================
        # Gate decision
        # ==============================================

        if use_table:

            final_rank = (
                reranked_rank
            )

            selected += 1

            if final_rank < baseline_rank:
                helped += 1

            elif final_rank > baseline_rank:
                hurt += 1

            else:
                unchanged += 1

        else:

            final_rank = (
                baseline_rank
            )

        gated_ranks.append(
            final_rank
        )

        per_query.append(
            {
                "query_id":
                    qid,

                "kind":
                    q.get("kind"),

                "gate_probability":
                    probability,

                "selected":
                    bool(
                        use_table
                    ),

                "baseline_rank":
                    int(
                        baseline_rank
                    ),

                "reranked_rank":
                    int(
                        reranked_rank
                    ),

                "final_rank":
                    int(
                        final_rank
                    ),
            }
        )

        if number % 50 == 0:

            print(
                f"Processed "
                f"{number}/"
                f"{len(queries)}"
            )

    # ==================================================
    # Overall results
    # ==================================================

    print()
    print("=" * 55)
    print("CRBENCH RESULTS")
    print("=" * 55)

    base_metrics = show(
        "LC + DESCRIPTION BASELINE",
        baseline_ranks,
    )

    gate_metrics = show(
        "QUERY-AWARE DEPLOT GATE",
        gated_ranks,
    )

    print()
    print("Gate diagnostics")
    print("----------------")

    print(
        "Selected:",
        selected,
        "/",
        len(gated_ranks),
        f"({100*selected/len(gated_ranks):.2f}%)",
    )

    print(
        "Selected + helped:",
        helped,
    )

    print(
        "Selected + hurt:",
        hurt,
    )

    print(
        "Selected + unchanged:",
        unchanged,
    )

    if selected:

        print(
            "Help precision:",
            f"{100*helped/selected:.2f}%",
        )

    # ==================================================
    # Precise / fuzzy
    # ==================================================

    for kind in [
        "precise",
        "fuzzy",
    ]:

        rows = [
            row
            for row in per_query
            if row["kind"] == kind
        ]

        if not rows:
            continue

        base = [
            row["baseline_rank"]
            for row in rows
        ]

        final = [
            row["final_rank"]
            for row in rows
        ]

        print()
        print(kind.upper())
        print("-" * len(kind))

        bm = metrics(base)
        fm = metrics(final)

        print(
            "Baseline R@1:",
            f"{100*bm['r1']:.2f}",
        )

        print(
            "Gate R@1:",
            f"{100*fm['r1']:.2f}",
        )

        print(
            "Baseline MRR:",
            f"{100*bm['mrr']:.2f}",
        )

        print(
            "Gate MRR:",
            f"{100*fm['mrr']:.2f}",
        )

    # ==================================================
    # Save
    # ==================================================

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUT_DIR / "per_query.jsonl",
        "w",
    ) as f:

        for row in per_query:

            f.write(
                json.dumps(row)
                + "\n"
            )

    summary = {
        "top_k":
            top_k,

        "rerank_alpha":
            alpha,

        "threshold":
            threshold,

        "validation_cross_source_auc":
            metadata["cross_source_auc"],

        "selected":
            selected,

        "helped":
            helped,

        "hurt":
            hurt,

        "unchanged":
            unchanged,

        "baseline":
            base_metrics,

        "gate":
            gate_metrics,
    }

    with open(
        OUT_DIR / "summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print(
        "Saved:",
        OUT_DIR / "summary.json",
    )

    print(
        "Saved:",
        OUT_DIR / "per_query.jsonl",
    )


if __name__ == "__main__":
    main()
