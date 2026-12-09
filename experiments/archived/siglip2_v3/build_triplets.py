"""Build V3 Query-to-Chart, Chart-to-Chart, and Chart-to-Table triplets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=os.path.expandvars("/scratch/$USER/chart_data_retrieval_v3"),
    )
    return parser.parse_args()


def choose_positive(positive_pool, negative):
    """Prefer a non-negative chart rendered with the negative chart's style."""
    exact = positive_pool[
        (positive_pool["style_id"] == negative["style_id"])
        & (positive_pool["chart_type"] == negative["chart_type"])
    ]
    if len(exact):
        return exact.sort_values("chart_id").iloc[0], "exact_style"

    same_type = positive_pool[
        positive_pool["chart_type"] == negative["chart_type"]
    ]
    if len(same_type):
        return same_type.sort_values("chart_id").iloc[0], "same_type"

    return positive_pool.sort_values("chart_id").iloc[0], "fallback"


def choose_chart_anchor(positives, positive_chart):
    """Choose a distinct same-data chart, preferring a different style."""
    alternatives = positives[
        positives["chart_id"] != positive_chart["chart_id"]
    ]
    if alternatives.empty:
        raise RuntimeError(
            f"No distinct Chart-to-Chart anchor for {positive_chart['chart_id']}"
        )

    different_style = alternatives[
        alternatives["style_id"] != positive_chart["style_id"]
    ]
    if len(different_style):
        alternatives = different_style

    variant_priority = {
        "anchor": 0,
        "hard_positive": 1,
        "positive": 2,
    }
    alternatives = alternatives.copy()
    alternatives["_variant_priority"] = (
        alternatives["variant_type"].map(variant_priority).fillna(99)
    )
    return alternatives.sort_values(
        ["_variant_priority", "chart_id"]
    ).iloc[0]


def image_path(row, image_root):
    return str(
        image_root
        / str(row["split"])
        / str(row["chart_type"])
        / Path(str(row["image_path"])).name
    )


def main():
    args = parse_args()
    root = Path(args.root)
    data_root = root / "data"
    image_root = root / "generated_charts"
    output_root = root / "triplets"
    output_root.mkdir(parents=True, exist_ok=True)

    charts = pd.read_parquet(
        data_root / "v3_full_generated_charts_data_preserving.parquet"
    )
    tables = pd.read_parquet(
        data_root / "v3_canonical_tables_deduplicated.parquet"
    )
    question_queries = pd.read_parquet(
        data_root / "v3_question_only_queries_deduplicated.parquet"
    )
    context_queries = pd.read_parquet(
        data_root / "v3_context_queries_deduplicated.parquet"
    )
    identity = pd.read_parquet(
        data_root / "v3_source_identity_map.parquet"
    )

    charts = charts[
        charts["image_exists_validated"]
        & charts["image_nonempty_validated"]
    ].copy()
    charts["resolved_image_path"] = charts.apply(
        image_path, axis=1, image_root=image_root
    )

    missing_images = [
        path
        for path in charts["resolved_image_path"].unique()
        if not Path(path).is_file()
    ]
    if missing_images:
        raise RuntimeError(
            f"{len(missing_images)} copied chart images are missing. "
            f"First example: {missing_images[0]}"
        )

    if tables["data_id"].duplicated().any():
        raise RuntimeError("Duplicate data_id values remain in canonical tables")

    tables_by_id = tables.set_index("data_id")
    if not tables_by_id.index.is_unique:
        raise RuntimeError("Canonical table index is not unique")

    question_queries = question_queries.copy()
    question_queries["query_variant"] = "question_only"
    question_queries["training_text"] = question_queries["retrieval_text"]
    question_queries["training_query_id"] = (
        question_queries["query_id"] + "__question_only"
    )

    context_queries = context_queries.copy()
    context_queries["query_variant"] = "context_enriched"
    context_queries["training_text"] = context_queries["retrieval_text"]
    context_queries["training_query_id"] = (
        context_queries["query_id"] + "__context_enriched"
    )

    queries = pd.concat(
        [question_queries, context_queries],
        ignore_index=True,
        sort=False,
    )

    source_splits = charts.groupby("source_data_id")["split"].nunique()
    if source_splits.max() != 1:
        raise RuntimeError("A source_data_id occurs in multiple chart splits")

    source_split = charts.groupby("source_data_id")["split"].first().to_dict()
    valid_sources = set(source_split)

    queries = queries[queries["data_id"].isin(valid_sources)].copy()
    queries["expected_split"] = queries["data_id"].map(source_split)
    split_mismatch = queries[queries["split"] != queries["expected_split"]]
    if len(split_mismatch):
        raise RuntimeError(
            f"{len(split_mismatch)} queries disagree with chart split"
        )

    retained_identity = identity[
        identity["source_data_id"].isin(valid_sources)
    ]
    hash_split_counts = retained_identity.groupby(
        "semantic_identity_hash"
    )["split"].nunique()
    leaking_hashes = hash_split_counts[hash_split_counts > 1]
    if len(leaking_hashes):
        raise RuntimeError(
            f"{len(leaking_hashes)} semantic identities cross splits"
        )

    queries_by_source = {
        source: group.sort_values(["training_query_id", "query_variant"])
        for source, group in queries.groupby("data_id")
    }

    records = []
    match_counts = {"exact_style": 0, "same_type": 0, "fallback": 0}

    for source_id, group in charts.groupby("source_data_id", sort=True):
        group = group.sort_values("chart_id")
        positives = group[~group["is_hard_negative"]]
        negatives = group[group["is_hard_negative"]]

        if len(positives) < 2 or negatives.empty:
            raise RuntimeError(
                f"Incomplete positive/negative group for {source_id}"
            )
        if not (positives["variant_type"] == "anchor").any():
            raise RuntimeError(f"No anchor variant for {source_id}")

        if source_id not in tables_by_id.index:
            raise RuntimeError(f"Missing original table for {source_id}")

        original_table = tables_by_id.loc[source_id]
        split = str(positives.iloc[0]["split"])

        for _, negative_chart in negatives.iterrows():
            # Include anchor, positive and hard-positive variants. This ensures
            # the positive can match the negative's rendering style exactly.
            positive_chart, match_type = choose_positive(
                positives, negative_chart
            )
            match_counts[match_type] += 1
            chart_anchor = choose_chart_anchor(positives, positive_chart)

            negative_table_id = str(negative_chart["table_data_id"])
            if negative_table_id not in tables_by_id.index:
                raise RuntimeError(
                    f"Missing negative table {negative_table_id}"
                )
            negative_table = tables_by_id.loc[negative_table_id]

            common = {
                "split": split,
                "source_data_id": source_id,
                "negative_source_data_id": negative_table_id,
                "negative_type": str(negative_chart["negative_type"]),
                "positive_chart_type": str(positive_chart["chart_type"]),
                "negative_chart_type": str(negative_chart["chart_type"]),
                "positive_style_id": str(positive_chart["style_id"]),
                "negative_style_id": str(negative_chart["style_id"]),
                "positive_variant_type": str(positive_chart["variant_type"]),
                "negative_variant_type": str(negative_chart["variant_type"]),
                "positive_num_rows": int(original_table["num_rows"]),
                "negative_num_rows": int(negative_table["num_rows"]),
                "style_match": match_type,
            }

            records.append(
                {
                    **common,
                    "pair_id": (
                        f"{source_id}__{negative_chart['chart_id']}__chart_chart"
                    ),
                    "task": "chart_chart",
                    "anchor_id": str(chart_anchor["chart_id"]),
                    "positive_id": str(positive_chart["chart_id"]),
                    "negative_id": str(negative_chart["chart_id"]),
                    "anchor_modality": "chart",
                    "positive_modality": "chart",
                    "negative_modality": "chart",
                    "anchor_image_path": str(
                        chart_anchor["resolved_image_path"]
                    ),
                    "positive_image_path": str(
                        positive_chart["resolved_image_path"]
                    ),
                    "negative_image_path": str(
                        negative_chart["resolved_image_path"]
                    ),
                    "anchor_text": None,
                    "positive_text": None,
                    "negative_text": None,
                    "query_variant": None,
                    "question_source": None,
                    "question": None,
                    "answer": None,
                    "query_scope": None,
                }
            )

            records.append(
                {
                    **common,
                    "pair_id": (
                        f"{positive_chart['chart_id']}__"
                        f"{negative_table_id}__chart_table"
                    ),
                    "task": "chart_table",
                    "anchor_id": str(positive_chart["chart_id"]),
                    "positive_id": source_id,
                    "negative_id": negative_table_id,
                    "anchor_modality": "chart",
                    "positive_modality": "table",
                    "negative_modality": "table",
                    "anchor_image_path": str(
                        positive_chart["resolved_image_path"]
                    ),
                    "positive_image_path": None,
                    "negative_image_path": None,
                    "anchor_text": None,
                    "positive_text": str(
                        original_table["canonical_table_text"]
                    ),
                    "negative_text": str(
                        negative_table["canonical_table_text"]
                    ),
                    "query_variant": None,
                    "question_source": None,
                    "question": None,
                    "answer": None,
                    "query_scope": None,
                }
            )

            source_queries = queries_by_source.get(source_id)
            if source_queries is not None:
                for _, query in source_queries.iterrows():
                    records.append(
                        {
                            **common,
                            "pair_id": (
                                f"{query['training_query_id']}__"
                                f"{negative_chart['chart_id']}"
                            ),
                            "task": "query_chart",
                            "anchor_id": str(query["training_query_id"]),
                            "positive_id": str(positive_chart["chart_id"]),
                            "negative_id": str(negative_chart["chart_id"]),
                            "anchor_modality": "query",
                            "positive_modality": "chart",
                            "negative_modality": "chart",
                            "anchor_image_path": None,
                            "positive_image_path": str(
                                positive_chart["resolved_image_path"]
                            ),
                            "negative_image_path": str(
                                negative_chart["resolved_image_path"]
                            ),
                            "anchor_text": str(query["training_text"]),
                            "positive_text": None,
                            "negative_text": None,
                            "query_variant": str(query["query_variant"]),
                            "question_source": str(query["question_source"]),
                            "question": str(query["question"]),
                            "answer": str(query["answer"]),
                            "query_scope": str(query["query_scope_v3"]),
                        }
                    )

    triplets = pd.DataFrame(records).sort_values(
        ["split", "task", "pair_id"]
    ).reset_index(drop=True)

    duplicate_pairs = triplets.duplicated(["task", "pair_id"])
    if duplicate_pairs.any():
        raise RuntimeError(
            f"{int(duplicate_pairs.sum())} duplicate triplets generated"
        )
    if (triplets["positive_id"] == triplets["negative_id"]).any():
        raise RuntimeError("A positive_id equals its negative_id")

    chart_chart = triplets[triplets["task"] == "chart_chart"]
    if (chart_chart["anchor_id"] == chart_chart["positive_id"]).any():
        raise RuntimeError("A Chart-to-Chart anchor equals its positive")

    chart_table = triplets[triplets["task"] == "chart_table"]
    same_table_text = chart_table["positive_text"] == chart_table["negative_text"]
    if same_table_text.any():
        raise RuntimeError(
            f"{int(same_table_text.sum())} table triplets have equal text"
        )

    query_columns = [
        "pair_id", "task", "split", "anchor_id", "positive_id",
        "negative_id", "anchor_modality", "positive_modality",
        "negative_modality", "source_data_id", "negative_source_data_id",
        "negative_type", "question_source", "question", "answer",
        "query_scope", "positive_chart_type", "negative_chart_type",
        "positive_style_id", "negative_style_id", "positive_variant_type",
        "negative_variant_type", "positive_image_path", "negative_image_path",
        "positive_num_rows", "negative_num_rows",
    ]
    query_chart = triplets[
        triplets["task"] == "query_chart"
    ][query_columns].copy()

    retrieval_columns = [
        "pair_id", "task", "split", "anchor_id", "positive_id",
        "negative_id", "anchor_modality", "positive_modality",
        "negative_modality", "source_data_id", "negative_type",
    ]
    retrieval = triplets[
        triplets["task"].isin(["chart_chart", "chart_table"])
    ][retrieval_columns].copy()

    triplets_path = output_root / "v3_siglip2_triplets.parquet"
    query_path = output_root / "v3_query_chart_pairs.parquet"
    retrieval_path = output_root / "v3_retrieval_pairs.parquet"
    triplets.to_parquet(triplets_path, index=False)
    query_chart.to_parquet(query_path, index=False)
    retrieval.to_parquet(retrieval_path, index=False)

    summary = {
        "total_triplets": int(len(triplets)),
        "unique_sources": int(triplets["source_data_id"].nunique()),
        "counts_by_task_and_split": (
            triplets.groupby(["task", "split"])
            .size().reset_index(name="count").to_dict("records")
        ),
        "counts_by_negative_type": (
            triplets.groupby(["task", "negative_type"])
            .size().reset_index(name="count").to_dict("records")
        ),
        "query_variants": (
            triplets.loc[
                triplets["task"] == "query_chart", "query_variant"
            ].value_counts(dropna=False).to_dict()
        ),
        "positive_style_matching": match_counts,
        "semantic_identity_cross_split_violations": 0,
        "missing_images": 0,
        "outputs": {
            "triplets": str(triplets_path),
            "query_chart_pairs": str(query_path),
            "retrieval_pairs": str(retrieval_path),
        },
    }

    summary_path = output_root / "v3_triplet_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
