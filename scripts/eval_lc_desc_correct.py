import json
from pathlib import Path

import numpy as np


EMB = Path("cache/crbench/emb")
QUERIES = Path("data/processed/crbench/queries.jsonl")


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
    return (
        x - x.mean()
    ) / (
        x.std() + 1e-8
    )


def metrics(ranks):
    ranks = np.asarray(ranks)

    return {
        "r1": np.mean(ranks <= 1),
        "r5": np.mean(ranks <= 5),
        "r10": np.mean(ranks <= 10),
        "mrr": np.mean(1.0 / ranks),
    }


def show(name, ranks):
    m = metrics(ranks)

    print()
    print(name)
    print("-" * len(name))
    print("Queries:", len(ranks))
    print(f"R@1:  {100*m['r1']:.2f}")
    print(f"R@5:  {100*m['r5']:.2f}")
    print(f"R@10: {100*m['r10']:.2f}")
    print(f"MRR:  {100*m['mrr']:.2f}")

    return m


def main():

    # --------------------------------------------
    # Long-CLIP space
    # --------------------------------------------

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

    # --------------------------------------------
    # BGE description space
    # --------------------------------------------

    desc = normalize(
        np.load(
            EMB / "desc.npy"
        )
    )

    bge_query = normalize(
        np.load(
            EMB / "query.npy"
        )
    )

    desc_ids = load_json(
        EMB / "desc.ids.json"
    )

    bge_query_ids = load_json(
        EMB / "query.ids.json"
    )

    # --------------------------------------------
    # ID maps
    # --------------------------------------------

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

    queries = load_jsonl(
        QUERIES
    )

    print("LC image:", lc_image.shape)
    print("LC query:", lc_query.shape)
    print("Description:", desc.shape)
    print("BGE query:", bge_query.shape)

    # --------------------------------------------
    # Align chart representations by chart ID
    # --------------------------------------------

    common_ids = [
        cid
        for cid in lc_image_ids
        if cid in desc_chart_index
    ]

    print(
        "Common charts:",
        len(common_ids),
    )

    lc_indices = np.asarray(
        [
            lc_chart_index[cid]
            for cid in common_ids
        ]
    )

    desc_indices = np.asarray(
        [
            desc_chart_index[cid]
            for cid in common_ids
        ]
    )

    aligned_lc = lc_image[
        lc_indices
    ]

    aligned_desc = desc[
        desc_indices
    ]

    chart_index = {
        cid: i
        for i, cid in enumerate(
            common_ids
        )
    }

    # --------------------------------------------
    # Evaluate
    # --------------------------------------------

    lc_ranks = []
    desc_ranks = []
    fusion_ranks = []

    precise_fusion = []
    fuzzy_fusion = []

    missing = 0

    for q in queries:

        qid = q["query_id"]

        if (
            qid not in lc_query_index
            or qid not in bge_query_index
        ):
            missing += 1
            continue

        positive_indices = [
            chart_index[cid]
            for cid in q["positives"]
            if cid in chart_index
        ]

        if not positive_indices:
            missing += 1
            continue

        # Long-CLIP score.
        lc_q = lc_query[
            lc_query_index[qid]
        ]

        lc_scores = (
            aligned_lc @ lc_q
        )

        # Description/BGE score.
        bge_q = bge_query[
            bge_query_index[qid]
        ]

        desc_scores = (
            aligned_desc @ bge_q
        )

        # Per-query z-score fusion.
        fusion_scores = (
            0.5 * zscore(lc_scores)
            + 0.5 * zscore(desc_scores)
        )

        def rank(scores):
            best_positive = max(
                scores[i]
                for i in positive_indices
            )

            return 1 + int(
                np.sum(
                    scores > best_positive
                )
            )

        r_lc = rank(lc_scores)
        r_desc = rank(desc_scores)
        r_fusion = rank(
            fusion_scores
        )

        lc_ranks.append(r_lc)
        desc_ranks.append(r_desc)
        fusion_ranks.append(
            r_fusion
        )

        if q.get("kind") == "precise":
            precise_fusion.append(
                r_fusion
            )

        elif q.get("kind") == "fuzzy":
            fuzzy_fusion.append(
                r_fusion
            )

    print()
    print(
        "===================================="
    )
    print(
        "CRBench two-space fusion"
    )
    print(
        "===================================="
    )

    show(
        "LONG-CLIP ONLY",
        lc_ranks,
    )

    show(
        "DESCRIPTION ONLY",
        desc_ranks,
    )

    show(
        "LONG-CLIP + DESCRIPTION 50/50",
        fusion_ranks,
    )

    show(
        "FUSION - PRECISE",
        precise_fusion,
    )

    show(
        "FUSION - FUZZY",
        fuzzy_fusion,
    )

    print()
    print(
        "Missing:",
        missing,
    )


if __name__ == "__main__":
    main()
