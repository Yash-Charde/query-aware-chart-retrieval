from __future__ import annotations



import json

from pathlib import Path



import numpy as np





EMB = Path("cache/crbench/emb")

QUERIES = Path("data/processed/crbench/queries.jsonl")





def load_json(path):

    with open(path) as f:

        return json.load(f)





def load_queries():

    rows = []

    with open(QUERIES) as f:

        for line in f:

            if line.strip():

                rows.append(json.loads(line))

    return rows





def summarize(ranks):

    ranks = np.asarray(ranks, dtype=np.int64)



    return {

        "n": len(ranks),

        "r1": np.mean(ranks <= 1),

        "r5": np.mean(ranks <= 5),

        "mrr": np.mean(1.0 / ranks),

    }





def show(name, ranks):

    m = summarize(ranks)



    print(f"\n{name}")

    print("-" * len(name))

    print("Queries:  ", m["n"])

    print(f"Recall@1: {m['r1']:.6f}")

    print(f"Recall@5: {m['r5']:.6f}")

    print(f"MRR:      {m['mrr']:.6f}")





def main():

    table = np.load(

        EMB / "deplot_table.npy"

    ).astype(np.float32)



    query = np.load(

        EMB / "bge_query.npy"

    ).astype(np.float32)



    table_ids = load_json(

        EMB / "deplot_table.ids.json"

    )



    query_ids = load_json(

        EMB / "bge_query.ids.json"

    )



    queries = load_queries()



    print("====================================")

    print("DePlot + BGE — CRBench Groups")

    print("====================================")

    print("Table embeddings:", table.shape)

    print("Query embeddings:", query.shape)



    table /= np.maximum(

        np.linalg.norm(table, axis=1, keepdims=True),

        1e-12,

    )



    query /= np.maximum(

        np.linalg.norm(query, axis=1, keepdims=True),

        1e-12,

    )



    table_index = {

        cid: i for i, cid in enumerate(table_ids)

    }



    query_index = {

        qid: i for i, qid in enumerate(query_ids)

    }



    overall = []

    precise = []

    fuzzy = []



    missing = 0



    for q in queries:

        qid = q["query_id"]



        if qid not in query_index:

            missing += 1

            continue



        candidates = (

            (q.get("extra") or {}).get("candidates")

            or []

        )



        if not candidates:

            missing += 1

            continue



        # All five candidate charts should have DePlot embeddings.

        if any(cid not in table_index for cid in candidates):

            missing += 1

            continue



        positive_ids = set(q["positives"])



        candidate_indices = [

            table_index[cid]

            for cid in candidates

        ]



        relevant_local = [

            i

            for i, cid in enumerate(candidates)

            if cid in positive_ids

        ]



        if not relevant_local:

            missing += 1

            continue



        qvec = query[query_index[qid]]



        scores = table[candidate_indices] @ qvec



        best_positive = max(

            scores[i]

            for i in relevant_local

        )



        rank = 1 + int(

            np.sum(scores > best_positive)

        )



        overall.append(rank)



        if q.get("kind") == "precise":

            precise.append(rank)

        elif q.get("kind") == "fuzzy":

            fuzzy.append(rank)



    show("5-CHART GROUP — OVERALL", overall)

    show("5-CHART GROUP — PRECISE", precise)

    show("5-CHART GROUP — FUZZY", fuzzy)



    print("\nDiagnostics")

    print("-----------")

    print("Missing:", missing)





if __name__ == "__main__":

    main()
