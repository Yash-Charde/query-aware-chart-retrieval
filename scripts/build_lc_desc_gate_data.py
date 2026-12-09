import argparse
import json
from pathlib import Path

import numpy as np


# Candidate pool fixed from validation evidence.
TOP_K = 20

# Candidate semantic weights.
ALPHAS = [
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
    1.00,
]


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


def rank_of_positive(
    scores,
    candidate_ids,
    positives,
):
    positive_set = set(positives)

    order = np.argsort(-scores)

    for rank, idx in enumerate(
        order,
        start=1,
    ):
        if candidate_ids[idx] in positive_set:
            return rank

    return None


def main():

    args = parse_args()

    source = args.source
    split = args.split

    emb = Path(
        f"cache/{source}/emb"
    )

    query_path = Path(
        f"data/processed/{source}/queries.jsonl"
    )

    print("=" * 50)
    print("BUILD QUERY-AWARE GATE DATA")
    print("=" * 50)
    print("Source:", source)
    print("Split:", split)
    print("Top-K:", TOP_K)

    # ==================================================
    # Long-CLIP
    # ==================================================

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

    # ==================================================
    # Description / BGE
    # ==================================================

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

    # ==================================================
    # DePlot
    # ==================================================

    table = normalize(
        np.load(
            emb / "table.npy"
        )
    )

    table_ids = load_json(
        emb / "table.ids.json"
    )

    # ==================================================
    # ID maps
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
    # Align chart universe
    # ==================================================

    chart_ids = [
        cid
        for cid in lc_image_ids
        if cid in desc_chart_index
    ]

    lc_chart_indices = np.asarray(
        [
            lc_chart_index[cid]
            for cid in chart_ids
        ]
    )

    desc_chart_indices = np.asarray(
        [
            desc_chart_index[cid]
            for cid in chart_ids
        ]
    )

    aligned_lc = lc_image[
        lc_chart_indices
    ]

    aligned_desc = desc[
        desc_chart_indices
    ]

    chart_index = {
        cid: i
        for i, cid in enumerate(
            chart_ids
        )
    }

    print(
        "Aligned charts:",
        len(chart_ids),
    )

    # ==================================================
    # Queries
    # ==================================================

    queries = load_jsonl(
        query_path
    )

    queries = [
        q
        for q in queries
        if q["split"] == split
        and q["query_id"]
        in lc_query_index
        and q["query_id"]
        in bge_query_index
    ]

    print(
        "Usable queries:",
        len(queries),
    )

    rows = []

    # ==================================================
    # Build examples
    # ==================================================

    for number, q in enumerate(
        queries,
        start=1,
    ):

        qid = q["query_id"]

        positives = [
            cid
            for cid in q["positives"]
            if cid in chart_index
        ]

        if not positives:
            continue

        lc_q = lc_query[
            lc_query_index[qid]
        ]

        bge_q = bge_query[
            bge_query_index[qid]
        ]

        # ----------------------------------------------
        # Long-CLIP + description global semantic score
        # ----------------------------------------------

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

        # ----------------------------------------------
        # Semantic baseline rank
        # ----------------------------------------------

        positive_indices = [
            chart_index[cid]
            for cid in positives
        ]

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

        # ----------------------------------------------
        # Top-K candidates
        # ----------------------------------------------

        candidate_indices = (
            np.argpartition(
                semantic_scores,
                -TOP_K,
            )[-TOP_K:]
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

        # ----------------------------------------------
        # DePlot candidate scores
        # ----------------------------------------------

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
                TOP_K,
                dtype=np.float32,
            )

        semantic_z = zscore(
            candidate_semantic
        )

        table_z = zscore(
            table_scores
        )

        # ----------------------------------------------
        # Query/candidate features
        # ----------------------------------------------

        table_order = np.argsort(
            -table_scores
        )

        features = {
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

        # ----------------------------------------------
        # Find best alpha for this query
        # ----------------------------------------------

        alpha_ranks = {}

        best_alpha = 1.0
        best_rank = baseline_rank

        for alpha in ALPHAS:

            fused = (
                alpha * semantic_z
                + (
                    1.0 - alpha
                ) * table_z
            )

            local_rank = rank_of_positive(
                fused,
                candidate_ids,
                positives,
            )

            if local_rank is None:
                rank = baseline_rank
            else:
                rank = local_rank

            alpha_ranks[
                f"{alpha:.2f}"
            ] = int(rank)

            # Prefer better rank.
            # On ties prefer larger alpha,
            # i.e. less intervention from DePlot.
            if (
                rank < best_rank
                or (
                    rank == best_rank
                    and alpha > best_alpha
                )
            ):
                best_rank = rank
                best_alpha = alpha

        rows.append(
            {
                "query_id":
                    qid,

                "source":
                    source,

                "split":
                    split,

                "baseline_rank":
                    int(
                        baseline_rank
                    ),

                "best_rank":
                    int(
                        best_rank
                    ),

                "best_alpha":
                    float(
                        best_alpha
                    ),

                "helped":
                    bool(
                        best_rank
                        < baseline_rank
                    ),

                "features":
                    features,

                "alpha_ranks":
                    alpha_ranks,
            }
        )

        if number % 500 == 0:

            print(
                f"Processed "
                f"{number}/"
                f"{len(queries)}"
            )

    # ==================================================
    # Summary
    # ==================================================

    helped = sum(
        row["helped"]
        for row in rows
    )

    print()
    print("=" * 50)
    print("SUMMARY")
    print("=" * 50)

    print(
        "Examples:",
        len(rows),
    )

    print(
        "Queries where some DePlot weight helps:",
        helped,
        "/",
        len(rows),
        f"({100*helped/len(rows):.2f}%)",
    )

    alpha_counts = {}

    for alpha in ALPHAS:

        count = sum(
            abs(
                row["best_alpha"]
                - alpha
            ) < 1e-6
            for row in rows
        )

        alpha_counts[
            f"{alpha:.2f}"
        ] = count

        print(
            f"Best alpha {alpha:.2f}:",
            count,
        )

    # ==================================================
    # Save
    # ==================================================

    out_dir = Path(
        "results/lc_desc_gate_data"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    out_path = (
        out_dir
        / f"{source}_{split}.jsonl"
    )

    with open(
        out_path,
        "w",
    ) as f:

        for row in rows:

            f.write(
                json.dumps(row)
                + "\n"
            )

    print()
    print(
        "Saved:",
        out_path,
    )


if __name__ == "__main__":
    main()
