import argparse
import json
from pathlib import Path

import numpy as np


# Candidate depths.
TOP_KS = [5, 10, 20]

# Weight on the existing Long-CLIP + Description score.
# 1.0 would mean no DePlot contribution.
DATA_ALPHAS = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95]


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--source",
        required=True,
        choices=[
            "chartqa",
            "c2t_statista",
            "c2t_pew",
        ],
    )

    p.add_argument(
        "--split",
        default="val",
    )

    return p.parse_args()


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
        "r1": float(
            np.mean(ranks <= 1)
        ),
        "r5": float(
            np.mean(ranks <= 5)
        ),
        "r10": float(
            np.mean(ranks <= 10)
        ),
        "mrr": float(
            np.mean(1.0 / ranks)
        ),
    }


def main():

    args = parse_args()

    source = args.source
    split = args.split

    emb = Path(
        f"cache/{source}/emb"
    )

    query_file = Path(
        f"data/processed/{source}/queries.jsonl"
    )

    print(
        "========================================"
    )
    print(
        "Long-CLIP + Description + DePlot"
    )
    print(
        "VALIDATION ONLY"
    )
    print(
        "========================================"
    )

    print("Source:", source)
    print("Split:", split)

    # ==========================================
    # Long-CLIP
    # ==========================================

    lc_image = normalize(
        np.load(
            emb / "lc_image.npy"
        )
    )

    lc_query = normalize(
        np.load(
            emb / "lc_query.npy"
        )
    )

    lc_image_ids = load_json(
        emb / "lc_image.ids.json"
    )

    lc_query_ids = load_json(
        emb / "lc_query.ids.json"
    )

    # ==========================================
    # Description / BGE
    # ==========================================

    desc = normalize(
        np.load(
            emb / "desc.npy"
        )
    )

    desc_ids = load_json(
        emb / "desc.ids.json"
    )

    bge_query = normalize(
        np.load(
            emb / "query.npy"
        )
    )

    bge_query_ids = load_json(
        emb / "query.ids.json"
    )

    # ==========================================
    # DePlot tables
    # ==========================================

    table = normalize(
        np.load(
            emb / "table.npy"
        )
    )

    table_ids = load_json(
        emb / "table.ids.json"
    )

    # ==========================================
    # Maps
    # ==========================================

    lc_chart_index = {
        cid: i
        for i, cid
        in enumerate(lc_image_ids)
    }

    desc_chart_index = {
        cid: i
        for i, cid
        in enumerate(desc_ids)
    }

    table_chart_index = {
        cid: i
        for i, cid
        in enumerate(table_ids)
    }

    lc_query_index = {
        qid: i
        for i, qid
        in enumerate(lc_query_ids)
    }

    bge_query_index = {
        qid: i
        for i, qid
        in enumerate(bge_query_ids)
    }

    # ==========================================
    # Align Long-CLIP + description charts
    # ==========================================

    common_chart_ids = [
        cid
        for cid in lc_image_ids
        if cid in desc_chart_index
    ]

    aligned_lc = lc_image[
        np.asarray(
            [
                lc_chart_index[cid]
                for cid in common_chart_ids
            ]
        )
    ]

    aligned_desc = desc[
        np.asarray(
            [
                desc_chart_index[cid]
                for cid in common_chart_ids
            ]
        )
    ]

    common_index = {
        cid: i
        for i, cid
        in enumerate(common_chart_ids)
    }

    print()
    print(
        "Common semantic charts:",
        len(common_chart_ids),
    )

    print(
        "Charts with tables:",
        len(table_ids),
    )

    # ==========================================
    # Validation queries
    # ==========================================

    all_queries = load_jsonl(
        query_file
    )

    queries = [
        q
        for q in all_queries
        if q["split"] == split
        and q["query_id"]
        in lc_query_index
        and q["query_id"]
        in bge_query_index
    ]

    print(
        "Usable validation queries:",
        len(queries),
    )

    # ==========================================
    # Containers
    # ==========================================

    baseline_ranks = []

    results = {}

    for k in TOP_KS:
        for alpha in DATA_ALPHAS:
            results[(k, alpha)] = []

    max_k = max(TOP_KS)

    # ==========================================
    # Evaluate
    # ==========================================

    for number, q in enumerate(
        queries,
        start=1,
    ):

        qid = q["query_id"]

        positive_indices = [
            common_index[cid]
            for cid in q["positives"]
            if cid in common_index
        ]

        if not positive_indices:
            continue

        lc_q = lc_query[
            lc_query_index[qid]
        ]

        bge_q = bge_query[
            bge_query_index[qid]
        ]

        # --------------------------------------
        # Strong semantic baseline
        # --------------------------------------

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

        # --------------------------------------
        # Top semantic candidates
        # --------------------------------------

        candidate_indices = (
            np.argpartition(
                semantic_scores,
                -max_k,
            )[-max_k:]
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

        for top_k in TOP_KS:

            candidates = (
                candidate_indices[
                    :top_k
                ]
            )

            candidate_ids = [
                common_chart_ids[i]
                for i in candidates
            ]

            candidate_semantic = (
                semantic_scores[
                    candidates
                ].astype(np.float32)
            )

            # ----------------------------------
            # DePlot table scores
            # ----------------------------------

            table_scores = []

            available = []

            for cid in candidate_ids:

                if cid in table_chart_index:

                    score = float(
                        table[
                            table_chart_index[
                                cid
                            ]
                        ]
                        @ bge_q
                    )

                    table_scores.append(
                        score
                    )

                    available.append(
                        True
                    )

                else:

                    table_scores.append(
                        np.nan
                    )

                    available.append(
                        False
                    )

            table_scores = np.asarray(
                table_scores,
                dtype=np.float32,
            )

            available = np.asarray(
                available,
                dtype=bool,
            )

            # Missing table = neutral table signal.
            if available.any():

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

            semantic_z = zscore(
                candidate_semantic
            )

            table_z = zscore(
                table_scores
            )

            positive_set = set(
                q["positives"]
            )

            # ----------------------------------
            # Data-weight sweep
            # ----------------------------------

            for alpha in DATA_ALPHAS:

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

                local_rank = None

                for rank, cid in enumerate(
                    reranked_ids,
                    start=1,
                ):

                    if cid in positive_set:

                        local_rank = rank
                        break

                # If correct chart was not inside
                # Top-K, preserve baseline rank.
                if local_rank is None:

                    final_rank = (
                        baseline_rank
                    )

                else:

                    final_rank = (
                        local_rank
                    )

                results[
                    (top_k, alpha)
                ].append(
                    final_rank
                )

        if number % 500 == 0:

            print(
                f"Processed "
                f"{number}/"
                f"{len(queries)}"
            )

    # ==========================================
    # Print baseline
    # ==========================================

    base = metrics(
        baseline_ranks
    )

    print()
    print(
        "========================================"
    )
    print(
        "SEMANTIC BASELINE"
    )
    print(
        "========================================"
    )

    print(
        f"R@1:  {100*base['r1']:.2f}"
    )

    print(
        f"R@5:  {100*base['r5']:.2f}"
    )

    print(
        f"R@10: {100*base['r10']:.2f}"
    )

    print(
        f"MRR:  {100*base['mrr']:.2f}"
    )

    # ==========================================
    # Print sweep
    # ==========================================

    print()
    print(
        "| K | alpha | R@1 | R@5 | "
        "R@10 | MRR |"
    )

    print(
        "|---:|---:|---:|---:|---:|---:|"
    )

    best = None

    for k in TOP_KS:

        for alpha in DATA_ALPHAS:

            m = metrics(
                results[
                    (k, alpha)
                ]
            )

            print(
                f"| {k} "
                f"| {alpha:.2f} "
                f"| {100*m['r1']:.2f} "
                f"| {100*m['r5']:.2f} "
                f"| {100*m['r10']:.2f} "
                f"| {100*m['mrr']:.2f} |"
            )

            if (
                best is None
                or m["mrr"]
                > best["metrics"]["mrr"]
            ):

                best = {
                    "k": k,
                    "alpha": alpha,
                    "metrics": m,
                }

    print()
    print(
        "========================================"
    )
    print(
        "BEST VALIDATION CONFIG"
    )
    print(
        "========================================"
    )

    print(
        "K:",
        best["k"],
    )

    print(
        "Alpha:",
        best["alpha"],
    )

    print(
        "R@1:",
        f"{100*best['metrics']['r1']:.2f}",
    )

    print(
        "MRR:",
        f"{100*best['metrics']['mrr']:.2f}",
    )


if __name__ == "__main__":
    main()
