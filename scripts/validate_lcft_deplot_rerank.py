import argparse

import json

from pathlib import Path



import numpy as np





TOP_KS = [10, 20, 50]

ALPHAS = [0.70, 0.80, 0.90, 0.95]





def parse_args():

    parser = argparse.ArgumentParser()



    parser.add_argument(

        "--source",

        required=True,

        choices=[

            "chartqa",

            "c2t_statista",

            "c2t_pew",

            "crbench",

        ],

    )



    parser.add_argument(

        "--split",

        default="val",

        choices=[

            "train",

            "val",

            "test",

        ],

    )



    return parser.parse_args()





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



    norm = np.linalg.norm(

        x,

        axis=1,

        keepdims=True,

    )



    return x / np.maximum(

        norm,

        1e-12,

    )





def metrics(ranks):

    ranks = np.asarray(ranks)



    if len(ranks) == 0:

        return {

            "n": 0,

            "r1": 0.0,

            "r5": 0.0,

            "r10": 0.0,

            "mrr": 0.0,

        }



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





def print_metrics(name, ranks):

    m = metrics(ranks)



    print()

    print(name)

    print("-" * len(name))



    print("Queries:", m["n"])

    print(

        f"R@1:  {100*m['r1']:.2f}"

    )

    print(

        f"R@5:  {100*m['r5']:.2f}"

    )

    print(

        f"R@10: {100*m['r10']:.2f}"

    )

    print(

        f"MRR:  {100*m['mrr']:.2f}"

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





def main():



    args = parse_args()



    source = args.source

    split = args.split



    emb_dir = Path(

        f"cache/{source}/emb"

    )



    query_file = Path(

        f"data/processed/{source}/queries.jsonl"

    )



    print(

        "========================================"

    )

    print(

        "LCFT + DePlot validation reranking"

    )

    print(

        "========================================"

    )



    print("Source:", source)

    print("Split:", split)



    # ==================================================

    # Load LCFT chart embeddings

    # ==================================================



    lcft_image = normalize(

        np.load(

            emb_dir / "lcft_image.npy"

        )

    )



    lcft_image_ids = load_json(

        emb_dir

        / "lcft_image.ids.json"

    )



    # ==================================================

    # Load LCFT query embeddings

    # ==================================================



    lcft_query = normalize(

        np.load(

            emb_dir / "lcft_query.npy"

        )

    )



    lcft_query_ids = load_json(

        emb_dir

        / "lcft_query.ids.json"

    )



    # ==================================================

    # Load DePlot/BGE table embeddings

    # ==================================================



    table = normalize(

        np.load(

            emb_dir / "table.npy"

        )

    )



    table_ids = load_json(

        emb_dir

        / "table.ids.json"

    )



    # ==================================================

    # Load BGE query embeddings

    # ==================================================



    bge_query = normalize(

        np.load(

            emb_dir / "query.npy"

        )

    )



    bge_query_ids = load_json(

        emb_dir

        / "query.ids.json"

    )



    # ==================================================

    # ID maps

    # ==================================================



    image_index = {

        cid: i

        for i, cid

        in enumerate(

            lcft_image_ids

        )

    }



    table_index = {

        cid: i

        for i, cid

        in enumerate(

            table_ids

        )

    }



    lcft_query_index = {

        qid: i

        for i, qid

        in enumerate(

            lcft_query_ids

        )

    }



    bge_query_index = {

        qid: i

        for i, qid

        in enumerate(

            bge_query_ids

        )

    }



    # ==================================================

    # Queries

    # ==================================================



    all_queries = load_jsonl(

        query_file

    )



    queries = [

        q

        for q in all_queries

        if q["split"] == split

    ]



    usable_queries = []



    for q in queries:



        qid = q["query_id"]



        if (

            qid in lcft_query_index

            and qid in bge_query_index

        ):

            usable_queries.append(q)



    print()

    print(

        "LCFT images:",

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

        "Processed queries:",

        len(queries),

    )



    print(

        "Usable queries:",

        len(usable_queries),

    )



    # ==================================================

    # Result containers

    # ==================================================



    baseline_ranks = []



    results = {}



    for k in TOP_KS:



        for alpha in ALPHAS:



            results[

                (k, alpha)

            ] = []



    per_query = []



    max_k = max(

        TOP_KS

    )



    # ==================================================

    # Evaluation

    # ==================================================



    for number, q in enumerate(

        usable_queries,

        start=1,

    ):



        qid = q["query_id"]



        # ----------------------------------------------

        # Query representations

        # ----------------------------------------------



        lc_q = lcft_query[

            lcft_query_index[qid]

        ]



        bge_q = bge_query[

            bge_query_index[qid]

        ]



        # ----------------------------------------------

        # Positive charts

        # ----------------------------------------------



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



        # ----------------------------------------------

        # Full-corpus LCFT scores

        # ----------------------------------------------



        lc_scores = (

            lcft_image

            @ lc_q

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



        # ----------------------------------------------

        # LCFT candidate set

        # ----------------------------------------------



        candidate_indices = (

            np.argpartition(

                lc_scores,

                -max_k,

            )[-max_k:]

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



        query_record = {

            "query_id": qid,

            "source": source,

            "split": split,

            "baseline_rank":

                int(

                    baseline_rank

                ),

            "configs": {},

        }



        # ==============================================

        # Rerank each candidate depth

        # ==============================================



        for top_k in TOP_KS:



            candidates = (

                candidate_indices[

                    :top_k

                ]

            )



            candidate_ids = [

                lcft_image_ids[i]

                for i in candidates

            ]



            candidate_lc_scores = (

                lc_scores[

                    candidates

                ].astype(

                    np.float32

                )

            )



            # ------------------------------------------

            # Table scores

            # ------------------------------------------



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



                    # Missing table.

                    # Use neutral score before z-scoring.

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



            table_available = (

                np.asarray(

                    table_available,

                    dtype=bool,

                )

            )



            # ------------------------------------------

            # Missing table handling

            # ------------------------------------------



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



            # ------------------------------------------

            # Normalize scores within candidate set

            # ------------------------------------------



            lc_z = zscore(

                candidate_lc_scores

            )



            table_z = zscore(

                candidate_table_scores

            )



            # Useful selector features.

            lc_margin_12 = float(

                candidate_lc_scores[0]

                - candidate_lc_scores[1]

            ) if top_k >= 2 else 0.0



            lc_margin_15 = float(

                candidate_lc_scores[0]

                - candidate_lc_scores[

                    min(

                        4,

                        top_k - 1,

                    )

                ]

            )



            table_order = np.argsort(

                -candidate_table_scores

            )



            table_margin_12 = float(

                candidate_table_scores[

                    table_order[0]

                ]

                - candidate_table_scores[

                    table_order[1]

                ]

            ) if top_k >= 2 else 0.0



            agreement = int(

                table_order[0] == 0

            )



            # ==========================================

            # Alpha sweep

            # ==========================================



            for alpha in ALPHAS:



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



                local_rank = None



                positive_set = set(

                    positive_ids

                )



                for rank, cid in enumerate(

                    reranked_ids,

                    start=1,

                ):



                    if cid in positive_set:



                        local_rank = rank



                        break



                # Positive outside candidate pool:

                # keep original LCFT rank.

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



                config_name = (

                    f"k{top_k}_"

                    f"a{alpha:.2f}"

                )



                query_record[

                    "configs"

                ][config_name] = {

                    "rank":

                        int(

                            final_rank

                        ),

                    "helped":

                        bool(

                            final_rank

                            < baseline_rank

                        ),

                    "hurt":

                        bool(

                            final_rank

                            > baseline_rank

                        ),

                }



            # Store selector features once per K.

            query_record[

                f"features_k{top_k}"

            ] = {

                "lc_top_score":

                    float(

                        candidate_lc_scores[

                            0

                        ]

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

                    agreement,

                "table_coverage":

                    float(

                        table_available.mean()

                    ),

            }



        per_query.append(

            query_record

        )



        if number % 250 == 0:



            print(

                f"Processed "

                f"{number}/"

                f"{len(usable_queries)}"

            )



    # ==================================================

    # Baseline

    # ==================================================



    print()

    print(

        "========================================"

    )



    print(

        "LCFT BASELINE"

    )



    print(

        "========================================"

    )



    print_metrics(

        "BASELINE",

        baseline_ranks,

    )



    # ==================================================

    # Reranking table

    # ==================================================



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



        for alpha in ALPHAS:



            ranks = results[

                (k, alpha)

            ]



            m = metrics(

                ranks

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

                > best[

                    "metrics"

                ]["mrr"]

            ):



                best = {

                    "k": k,

                    "alpha": alpha,

                    "metrics": m,

                }



    # ==================================================

    # Best validation configuration

    # ==================================================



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



    # ==================================================

    # Save per-query data

    # ==================================================



    out_dir = Path(

        "results"

    ) / "selector_validation"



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



        for row in per_query:



            f.write(

                json.dumps(row)

                + "\n"

            )



    print()

    print(

        "Saved per-query results:",

        out_path,

    )





if __name__ == "__main__":

    main()
