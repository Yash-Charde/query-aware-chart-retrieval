import json
import numpy as np

from qacr.config import load_config
from qacr.io import load_queries


# ============================================================
# Configuration
# ============================================================

cfg = load_config("configs/default.yaml", [])

SOURCE = "chartqa"
BATCH_SIZE = 256


# ============================================================
# Load queries
# ============================================================

queries = load_queries(cfg, SOURCE)

query_lookup = {
    q["query_id"]: q
    for q in queries
}


# ============================================================
# Load CLIP embeddings
# ============================================================

image_emb = np.load(
    "cache/chartqa/emb/clip_image.npy"
).astype(np.float32)

query_emb = np.load(
    "cache/chartqa/emb/clip_query.npy"
).astype(np.float32)


with open(
    "cache/chartqa/emb/clip_image.ids.json"
) as f:
    image_ids = json.load(f)


with open(
    "cache/chartqa/emb/clip_query.ids.json"
) as f:
    query_ids = json.load(f)


print("Image embeddings:", image_emb.shape)
print("Query embeddings:", query_emb.shape)

print("Image IDs:", len(image_ids))
print("Query IDs:", len(query_ids))


# ============================================================
# Sanity checks
# ============================================================

assert len(image_ids) == image_emb.shape[0]
assert len(query_ids) == query_emb.shape[0]

assert image_emb.shape[1] == 512
assert query_emb.shape[1] == 512


# ============================================================
# Chart ID -> embedding row
# ============================================================

chart_index = {
    chart_id: i
    for i, chart_id in enumerate(image_ids)
}


# ============================================================
# Metrics
# ============================================================

recall1 = 0
recall5 = 0
recall10 = 0

reciprocal_rank_sum = 0.0

evaluated = 0
missing_query = 0
missing_positive = 0


# ============================================================
# Evaluation
# ============================================================

for start in range(
    0,
    len(query_ids),
    BATCH_SIZE,
):

    end = min(
        start + BATCH_SIZE,
        len(query_ids),
    )

    q_batch = query_emb[start:end]

    # CLIP embeddings are L2 normalized,
    # therefore dot product = cosine similarity.
    scores = q_batch @ image_emb.T


    for local_idx in range(
        end - start
    ):

        query_id = query_ids[
            start + local_idx
        ]

        query = query_lookup.get(
            query_id
        )

        if query is None:
            missing_query += 1
            continue


        # ----------------------------------------------------
        # Gold charts
        # ----------------------------------------------------

        positives = query.get(
            "positives",
            [],
        )

        positive_indices = [
            chart_index[p]
            for p in positives
            if p in chart_index
        ]


        if not positive_indices:
            missing_positive += 1
            continue


        row = scores[local_idx]


        # ----------------------------------------------------
        # Rank all charts
        # ----------------------------------------------------

        ranking = np.argsort(
            -row
        )


        # Convert chart index -> rank.
        #
        # rank_positions[i] gives the
        # 0-based rank of chart i.
        rank_positions = np.empty_like(
            ranking
        )

        rank_positions[
            ranking
        ] = np.arange(
            len(ranking)
        )


        # If there are multiple positive charts,
        # use the best-ranked positive.
        best_rank = min(
            int(
                rank_positions[p]
            )
            for p in positive_indices
        ) + 1


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        evaluated += 1


        if best_rank <= 1:
            recall1 += 1


        if best_rank <= 5:
            recall5 += 1


        if best_rank <= 10:
            recall10 += 1


        reciprocal_rank_sum += (
            1.0 / best_rank
        )


    if start % 2560 == 0:

        print(
            f"Processed "
            f"{min(end, len(query_ids))}"
            f"/{len(query_ids)} queries"
        )


# ============================================================
# Results
# ============================================================

print()
print("====================================")
print("CLIP ViT-B/16 — ChartQA Retrieval")
print("====================================")

print(
    "Evaluated queries:",
    evaluated,
)

print(
    "Missing queries:",
    missing_query,
)

print(
    "Queries with missing positives:",
    missing_positive,
)


if evaluated == 0:

    raise RuntimeError(
        "No queries could be evaluated."
    )


r1 = recall1 / evaluated
r5 = recall5 / evaluated
r10 = recall10 / evaluated

mrr = (
    reciprocal_rank_sum
    / evaluated
)


print()
print(f"Recall@1:  {r1:.6f}")
print(f"Recall@5:  {r5:.6f}")
print(f"Recall@10: {r10:.6f}")
print(f"MRR:       {mrr:.6f}")

print()
print("====================================")
