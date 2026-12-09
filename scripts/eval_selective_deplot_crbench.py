import json
import pickle
from pathlib import Path

import numpy as np


EMB_DIR = Path("cache/crbench/emb")
QUERY_FILE = Path("data/processed/crbench/queries.jsonl")

SELECTOR_DIR = Path("runs/deplot_selector")

OUTPUT_DIR = Path(
    "results/crbench_selective_deplot"
)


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


def print_metrics(title, ranks):
    m = metrics(ranks)

    print()
    print(title)
    print("-" * len(title))

    print("Queries:", m["n"])
    print(f"R@1:  {100*m['r1']:.2f}")
    print(f"R@5:  {100*m['r5']:.2f}")
    print(f"R@10: {100*m['r10']:.2f}")
    print(f"MRR:  {100*m['mrr']:.2f}")

    return m


def main():

    # ==============================================
    # Load frozen selector configuration
    # ==============================================

    metadata = load_json(
        SELECTOR_DIR / "metadata.json"
    )

    with open(
        SELECTOR_DIR / "selector.pkl",
        "rb",
    ) as f:
        selector = pickle.load(f)

    top_k = int(
        metadata["top_k"]
    )

    alpha = float(
        metadata["alpha"]
    )

    threshold = float(
        metadata["threshold"]
    )

    feature_names = metadata[
        "features"
    ]

    print(
        "========================================"
    )
    print(
        "FROZEN SELECTIVE DEPLOT - CRBENCH"
    )
    print(
        "========================================"
    )

    print("Top-K:", top_k)
    print("Alpha:", alpha)
    print("Threshold:", threshold)

    print(
        "Validation cross-source AUC:",
        metadata.get(
            "cross_source_auc"
        ),
    )

    # ==============================================
    # Load LCFT
    # ==============================================

    lcft_image = normalize(
        np.load(
            EMB_DIR / "lcft_image.npy"
        )
    )

    lcft_query = normalize(
        np.load(
            EMB_DIR / "lcft_query.npy"
        )
    )

    lcft_image_ids = load_json(
        EMB_DIR
        / "lcft_image.ids.json"
    )

    lcft_query_ids = load_json(
        EMB_DIR
        / "lcft_query.ids.json"
    )

    # ==============================================
    # Load DePlot / BGE
    # ==============================================

    table = normalize(
        np.load(
            EMB_DIR / "table.npy"
        )
    )

    table_ids = load_json(
        EMB_DIR
        / "table.ids.json"
    )

    bge_query = normalize(
        np.load(
            EMB_DIR / "query.npy"
        )
    )

    bge_query_ids = load_json(
        EMB_DIR
        / "query.ids.json"
    )

    # ==============================================
    # Maps
    # ==============================================

    image_index = {
        cid: i
        for i, cid
        in enumerate(lcft_image_ids)
    }

    table_index = {
        cid: i
        for i, cid
        in enumerate(table_ids)
    }

    lcft_query_index = {
        qid: i
        for i, qid
        in enumerate(lcft_query_ids)
    }

    bge_query_index = {
        qid: i
        for i, qid
        in enumerate(bge_query_ids)
    }

    queries = load_jsonl(
        QUERY_FILE
    )

    print()
    print(
        "LCFT charts:",
        lcft_image.shape,
    )

    print(
        "Tables:",
        table.shape,
    )

    print(
        "LCFT queries:",
        lcft_query.shape,
    )

    print(
        "BGE queries:",
        bge_query.shape,
    )

    print(
        "CRBench queries:",
        len(queries),
    )

    # ==============================================
    # Results
    # ==============================================

    baseline_ranks = []
    selective_ranks = []

    selected_count = 0

    selected_helped = 0
    selected_hurt = 0
    selected_same = 0

    per_query = []

    # ==============================================
    # Evaluate
    # ==============================================

    for number, q in enumerate(
        queries,
        start=1,
    ):

        qid = q["query_id"]

        if (
            qid not in lcft_query_index
            or qid not in bge_query_index
        ):
            continue

        lc_q = lcft_query[
            lcft_query_index[qid]
        ]

        bge_q = bge_query[
            bge_query_index[qid]
        ]

        positive_ids = [
            cid
            for cid in q["positives"]
            if cid in image_index
        ]

        if not positive_ids:
            continue

        positive_indices = [
            image_index[cid]
            for cid in positive_ids
        ]

        # ==========================================
        # Full-corpus LCFT
        # ==========================================

        lc_scores = (
            lcft_image @ lc_q
        )

        best_positive_score = max(
            lc_scores[i]
            for i in positive_indices
        )

        baseline_rank = (
            1
            + int(
                np.sum(
                    lc_scores
                    > best_positive_score
                )
            )
        )

        baseline_ranks.append(
            baseline_rank
        )

        # ==========================================
        # LCFT Top-K
        # ==========================================

        candidate_indices = (
            np.argpartition(
                lc_scores,
                -top_k,
            )[-top_k:]
        )

        candidate_indices = (
            candidate_indices[
                np.argsort(
                    -lc_scores[
                        candidate_indices
                    ]
                )
            ]
        )

        candidate_ids = [
            lcft_image_ids[i]
            for i in candidate_indices
        ]

        candidate_lc_scores = (
            lc_scores[
                candidate_indices
            ].astype(np.float32)
        )

        # ==========================================
        # DePlot scores
        # ==========================================

        candidate_table_scores = []
        table_available = []

        for cid in candidate_ids:

            if cid in table_index:

                score = float(
                    table[
                        table_index[cid]
                    ]
                    @ bge_q
                )

                candidate_table_scores.append(
                    score
                )

                table_available.append(
                    True
                )

            else:

                candidate_table_scores.append(
                    np.nan
                )

                table_available.append(
                    False
                )

        candidate_table_scores = (
            np.asarray(
                candidate_table_scores,
                dtype=np.float32,
            )
        )

        table_available = np.asarray(
            table_available,
            dtype=bool,
        )

        if table_available.any():

            mean_table = float(
                np.nanmean(
                    candidate_table_scores
                )
            )

            candidate_table_scores = (
                np.where(
                    np.isnan(
                        candidate_table_scores
                    ),
                    mean_table,
                    candidate_table_scores,
                )
            )

        else:

            candidate_table_scores = (
                np.zeros(
                    top_k,
                    dtype=np.float32,
                )
            )

        # ==========================================
        # Selector features
        # ==========================================

        table_order = np.argsort(
            -candidate_table_scores
        )

        lc_margin_12 = float(
            candidate_lc_scores[0]
            - candidate_lc_scores[1]
        )

        lc_margin_15 = float(
            candidate_lc_scores[0]
            - candidate_lc_scores[
                min(
                    4,
                    top_k - 1,
                )
            ]
        )

        table_margin_12 = float(
            candidate_table_scores[
                table_order[0]
            ]
            - candidate_table_scores[
                table_order[1]
            ]
        )

        feature_dict = {
            "lc_top_score":
                float(
                    candidate_lc_scores[0]
                ),

            "lc_margin_12":
                lc_margin_12,

            "lc_margin_15":
                lc_margin_15,

            "lc_std":
                float(
                    candidate_lc_scores.std()
                ),

            "table_top_score":
                float(
                    candidate_table_scores[
                        table_order[0]
                    ]
                ),

            "table_margin_12":
                table_margin_12,

            "table_std":
                float(
                    candidate_table_scores.std()
                ),

            "agreement":
                int(
                    table_order[0] == 0
                ),

            "table_coverage":
                float(
                    table_available.mean()
                ),
        }

        feature_vector = np.asarray(
            [
                feature_dict[name]
                for name in feature_names
            ],
            dtype=np.float32,
        ).reshape(1, -1)

        probability = float(
            selector.predict_proba(
                feature_vector
            )[0, 1]
        )

        use_deplot = (
            probability >= threshold
        )

        # ==========================================
        # Frozen reranking
        # ==========================================

        lc_z = zscore(
            candidate_lc_scores
        )

        table_z = zscore(
            candidate_table_scores
        )

        fused = (
            alpha * lc_z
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
            positive_ids
        )

        reranked_local_rank = None

        for rank, cid in enumerate(
            reranked_ids,
            start=1,
        ):

            if cid in positive_set:

                reranked_local_rank = rank
                break

        if reranked_local_rank is None:

            reranked_rank = (
                baseline_rank
            )

        else:

            reranked_rank = (
                reranked_local_rank
            )

        # ==========================================
        # Selector decision
        # ==========================================

        if use_deplot:

            final_rank = reranked_rank

            selected_count += 1

            if final_rank < baseline_rank:
                selected_helped += 1

            elif final_rank > baseline_rank:
                selected_hurt += 1

            else:
                selected_same += 1

        else:

            final_rank = baseline_rank

        selective_ranks.append(
            final_rank
        )

        per_query.append(
            {
                "query_id": qid,
                "kind": q.get(
                    "kind"
                ),
                "selector_probability":
                    probability,
                "selected":
                    bool(
                        use_deplot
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

    # ==============================================
    # Metrics
    # ==============================================

    print()
    print(
        "========================================"
    )
    print(
        "RESULTS"
    )
    print(
        "========================================"
    )

    baseline_metrics = print_metrics(
        "LCFT BASELINE",
        baseline_ranks,
    )

    selective_metrics = print_metrics(
        "SELECTIVE DEPLOT",
        selective_ranks,
    )

    print()
    print("Selector diagnostics")
    print("--------------------")

    print(
        "Selected:",
        selected_count,
        "/",
        len(selective_ranks),
        f"({100*selected_count/len(selective_ranks):.2f}%)",
    )

    print(
        "Selected + helped:",
        selected_helped,
    )

    print(
        "Selected + hurt:",
        selected_hurt,
    )

    print(
        "Selected + unchanged:",
        selected_same,
    )

    if selected_count:

        print(
            "Precision among selected:",
            f"{100*selected_helped/selected_count:.2f}%",
        )

    # ==============================================
    # Precise / fuzzy
    # ==============================================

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
        print(
            kind.upper()
        )
        print(
            "-" * len(kind)
        )

        bm = metrics(base)
        fm = metrics(final)

        print(
            "Baseline R@1:",
            f"{100*bm['r1']:.2f}",
        )

        print(
            "Selective R@1:",
            f"{100*fm['r1']:.2f}",
        )

        print(
            "Baseline MRR:",
            f"{100*bm['mrr']:.2f}",
        )

        print(
            "Selective MRR:",
            f"{100*fm['mrr']:.2f}",
        )

    # ==============================================
    # Save
    # ==============================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_DIR / "per_query.jsonl",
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

        "alpha":
            alpha,

        "threshold":
            threshold,

        "selected":
            selected_count,

        "selected_helped":
            selected_helped,

        "selected_hurt":
            selected_hurt,

        "baseline":
            baseline_metrics,

        "selective":
            selective_metrics,
    }

    with open(
        OUTPUT_DIR / "summary.json",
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
        OUTPUT_DIR / "summary.json",
    )

    print(
        "Saved:",
        OUTPUT_DIR / "per_query.jsonl",
    )


if __name__ == "__main__":
    main()
