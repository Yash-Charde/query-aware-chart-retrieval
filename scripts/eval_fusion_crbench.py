from __future__ import annotations



import json

from pathlib import Path



import numpy as np





EMB = Path("cache/crbench/emb")

QUERIES = Path("data/processed/crbench/queries.jsonl")



ALPHAS = [0.00, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00]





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





def normalize(x):

    x = x.astype(np.float32)

    return x / np.maximum(

        np.linalg.norm(x, axis=1, keepdims=True),

        1e-12,

    )





def metrics(ranks):

    ranks = np.asarray(ranks)



    return {

        "r1": float(np.mean(ranks == 1)),

        "mrr": float(np.mean(1.0 / ranks)),

    }





def main():

    clip_chart = normalize(

        np.load(EMB / "clip_image.npy")

    )



    clip_query = normalize(

        np.load(EMB / "clip_query.npy")

    )



    table = normalize(

        np.load(EMB / "deplot_table.npy")

    )



    bge_query = normalize(

        np.load(EMB / "bge_query.npy")

    )



    clip_chart_ids = load_json(

        EMB / "clip_image.ids.json"

    )



    clip_query_ids = load_json(

        EMB / "clip_query.ids.json"

    )



    table_ids = load_json(

        EMB / "deplot_table.ids.json"

    )



    bge_query_ids = load_json(

        EMB / "bge_query.ids.json"

    )



    clip_chart_idx = {

        x: i for i, x in enumerate(clip_chart_ids)

    }



    clip_query_idx = {

        x: i for i, x in enumerate(clip_query_ids)

    }



    table_idx = {

        x: i for i, x in enumerate(table_ids)

    }



    bge_query_idx = {

        x: i for i, x in enumerate(bge_query_ids)

    }



    queries = load_queries()



    results = {

        a: {

            "overall": [],

            "precise": [],

            "fuzzy": [],

        }

        for a in ALPHAS

    }



    for q in queries:

        qid = q["query_id"]

        candidates = (q.get("extra") or {}).get(

            "candidates", []

        )



        positives = set(q["positives"])



        if not candidates:

            continue



        clip_q = clip_query[

            clip_query_idx[qid]

        ]



        bge_q = bge_query[

            bge_query_idx[qid]

        ]



        clip_scores = np.array([

            clip_chart[clip_chart_idx[cid]] @ clip_q

            for cid in candidates

        ])



        table_scores = np.array([

            table[table_idx[cid]] @ bge_q

            for cid in candidates

        ])



        relevant = [

            i

            for i, cid in enumerate(candidates)

            if cid in positives

        ]



        for alpha in ALPHAS:

            scores = (

                alpha * clip_scores

                + (1.0 - alpha) * table_scores

            )



            best_positive = max(

                scores[i] for i in relevant

            )



            rank = 1 + int(

                np.sum(scores > best_positive)

            )



            results[alpha]["overall"].append(rank)



            kind = q.get("kind")



            if kind == "precise":

                results[alpha]["precise"].append(rank)

            elif kind == "fuzzy":

                results[alpha]["fuzzy"].append(rank)



    print(

        "| alpha | overall R@1 | overall MRR | "

        "precise R@1 | fuzzy R@1 |"

    )

    print(

        "|---:|---:|---:|---:|---:|"

    )



    for alpha in ALPHAS:

        o = metrics(results[alpha]["overall"])

        p = metrics(results[alpha]["precise"])

        f = metrics(results[alpha]["fuzzy"])



        print(

            f"| {alpha:.2f} "

            f"| {100*o['r1']:.1f} "

            f"| {100*o['mrr']:.1f} "

            f"| {100*p['r1']:.1f} "

            f"| {100*f['r1']:.1f} |"

        )





if __name__ == "__main__":

    main()
