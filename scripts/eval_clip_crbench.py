import json

from pathlib import Path



import numpy as np





CACHE = Path("cache/crbench/emb")

PROCESSED = Path("data/processed/crbench")





def load_jsonl(path):

    with open(path, "r") as f:

        return [json.loads(line) for line in f if line.strip()]





def load_ids(name):

    with open(CACHE / f"{name}.ids.json", "r") as f:

        return json.load(f)





def metrics_from_ranks(ranks):

    ranks = np.asarray(ranks)



    return {

        "n": len(ranks),

        "r1": float(np.mean(ranks <= 1)),

        "r5": float(np.mean(ranks <= 5)),

        "r10": float(np.mean(ranks <= 10)),

        "mrr": float(np.mean(1.0 / ranks)),

    }





def print_metrics(title, m):

    print(f"\n{title}")

    print("-" * len(title))

    print("Queries:   ", m["n"])

    print(f"Recall@1:  {m['r1']:.6f}")

    print(f"Recall@5:  {m['r5']:.6f}")

    print(f"Recall@10: {m['r10']:.6f}")

    print(f"MRR:       {m['mrr']:.6f}")





def main():

    image_emb = np.load(CACHE / "clip_image.npy").astype(np.float32)

    query_emb = np.load(CACHE / "clip_query.npy").astype(np.float32)



    image_ids = load_ids("clip_image")

    query_ids = load_ids("clip_query")



    charts = load_jsonl(PROCESSED / "charts.jsonl")

    queries = load_jsonl(PROCESSED / "queries.jsonl")



    print("====================================")

    print("CLIP ViT-B/16 — CRBench Retrieval")

    print("====================================")

    print("Image embeddings:", image_emb.shape)

    print("Query embeddings:", query_emb.shape)

    print("Charts:", len(charts))

    print("Queries:", len(queries))



    image_index = {cid: i for i, cid in enumerate(image_ids)}

    query_index = {qid: i for i, qid in enumerate(query_ids)}



    # Normalize defensively.

    image_emb /= np.maximum(

        np.linalg.norm(image_emb, axis=1, keepdims=True), 1e-12

    )

    query_emb /= np.maximum(

        np.linalg.norm(query_emb, axis=1, keepdims=True), 1e-12

    )



    overall_ranks = []

    precise_ranks = []

    fuzzy_ranks = []



    group_ranks = []

    precise_group_ranks = []

    fuzzy_group_ranks = []



    missing_queries = 0

    missing_positives = 0

    missing_candidates = 0



    for q in queries:

        qid = q["query_id"]



        if qid not in query_index:

            missing_queries += 1

            continue



        positives = [

            image_index[cid]

            for cid in q["positives"]

            if cid in image_index

        ]



        if not positives:

            missing_positives += 1

            continue



        qvec = query_emb[query_index[qid]]



        # -----------------------------------

        # Full-corpus retrieval

        # -----------------------------------

        scores = image_emb @ qvec



        # Rank = 1 + number of charts scoring above the best positive.

        best_positive_score = max(scores[p] for p in positives)

        rank = 1 + int(np.sum(scores > best_positive_score))



        overall_ranks.append(rank)



        kind = q.get("kind")



        if kind == "precise":

            precise_ranks.append(rank)

        elif kind == "fuzzy":

            fuzzy_ranks.append(rank)



        # -----------------------------------

        # CRBench 5-chart candidate group

        # -----------------------------------

        candidates = (q.get("extra") or {}).get("candidates") or []



        candidate_indices = [

            image_index[cid]

            for cid in candidates

            if cid in image_index

        ]



        if len(candidate_indices) < 2:

            missing_candidates += 1

            continue



        candidate_scores = scores[candidate_indices]



        # Best relevant chart within the candidate group.

        positive_set = set(positives)



        relevant_local = [

            i

            for i, global_idx in enumerate(candidate_indices)

            if global_idx in positive_set

        ]



        if not relevant_local:

            missing_candidates += 1

            continue



        best_group_positive_score = max(

            candidate_scores[i] for i in relevant_local

        )



        group_rank = 1 + int(

            np.sum(candidate_scores > best_group_positive_score)

        )



        group_ranks.append(group_rank)



        if kind == "precise":

            precise_group_ranks.append(group_rank)

        elif kind == "fuzzy":

            fuzzy_group_ranks.append(group_rank)



    print_metrics(

        "FULL CORPUS — OVERALL",

        metrics_from_ranks(overall_ranks),

    )



    print_metrics(

        "FULL CORPUS — PRECISE",

        metrics_from_ranks(precise_ranks),

    )



    print_metrics(

        "FULL CORPUS — FUZZY",

        metrics_from_ranks(fuzzy_ranks),

    )



    print_metrics(

        "5-CHART GROUP — OVERALL",

        metrics_from_ranks(group_ranks),

    )



    print_metrics(

        "5-CHART GROUP — PRECISE",

        metrics_from_ranks(precise_group_ranks),

    )



    print_metrics(

        "5-CHART GROUP — FUZZY",

        metrics_from_ranks(fuzzy_group_ranks),

    )



    print("\nDiagnostics")

    print("-----------")

    print("Missing queries:", missing_queries)

    print("Missing positives:", missing_positives)

    print("Missing candidate groups:", missing_candidates)





if __name__ == "__main__":

    main()
