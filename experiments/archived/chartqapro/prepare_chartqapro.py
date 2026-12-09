#!/usr/bin/env python3
"""Prepare ChartQAPro as an external query-to-chart retrieval benchmark.

The script downloads the official Hugging Face Parquet file, extracts one PNG
per unique chart, turns each question into a retrieval query, and optionally
removes charts whose perceptual hash is within a configurable distance of a
ChartQA training image.

It intentionally never writes answers into charts.jsonl or queries.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable

import imagehash
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image
from tqdm import tqdm


LOG = logging.getLogger("prepare_chartqapro")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ChartQAPro for qacr query-to-chart retrieval"
    )
    parser.add_argument(
        "--output-root",
        default=os.path.expandvars("/scratch/$USER/chartqapro"),
        help="Root for extracted images, processed JSONL, and audit files",
    )
    parser.add_argument(
        "--hf-cache",
        default=os.path.expandvars("/scratch/$USER/hf_cache"),
        help="Hugging Face download cache",
    )
    parser.add_argument(
        "--dataset",
        default="ahmed-masry/ChartQAPro",
        help="Official Hugging Face dataset repository",
    )
    parser.add_argument(
        "--dataset-file",
        default="data/test-00000-of-00001.parquet",
        help="Parquet path inside the dataset repository",
    )
    parser.add_argument(
        "--dedup-against",
        default="data/raw/ChartQA/ChartQA Dataset/train/png",
        help="ChartQA training image directory; pass an empty string to disable",
    )
    parser.add_argument(
        "--phash-distance",
        type=int,
        default=4,
        help="Exclude test charts within this pHash Hamming distance of training",
    )
    return parser.parse_args()


def jsonl_write(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalized_name(name: str) -> str:
    return "".join(character.lower() for character in name if character.isalnum())


def find_column(frame: pd.DataFrame, candidates: Iterable[str]) -> str:
    by_normalized = {normalized_name(column): column for column in frame.columns}
    for candidate in candidates:
        key = normalized_name(candidate)
        if key in by_normalized:
            return by_normalized[key]
    raise KeyError(
        f"None of {list(candidates)!r} found. Available columns: {list(frame.columns)!r}"
    )


def scalar_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        parts = [scalar_text(item).strip() for item in value]
        return " ".join(part for part in parts if part)
    return str(value).strip()


def image_from_value(value: Any, parquet_dir: Path) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")

    if isinstance(value, memoryview):
        value = value.tobytes()

    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(value))).convert("RGB")

    if isinstance(value, dict):
        raw = value.get("bytes")
        if isinstance(raw, memoryview):
            raw = raw.tobytes()
        if raw:
            return Image.open(io.BytesIO(raw)).convert("RGB")

        relative_path = value.get("path")
        if relative_path:
            candidate = Path(relative_path)
            if not candidate.is_absolute():
                candidate = parquet_dir / candidate
            return Image.open(candidate).convert("RGB")

    if isinstance(value, str) and value:
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = parquet_dir / candidate
        return Image.open(candidate).convert("RGB")

    raise TypeError(f"Unsupported image value: {type(value)!r}")


def pixel_digest(image: Image.Image) -> str:
    image = image.convert("RGB")
    header = f"{image.width}x{image.height}:RGB:".encode("ascii")
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def phash_int(image: Image.Image) -> int:
    return int(str(imagehash.phash(image.convert("RGB"))), 16)


def load_training_hashes(directory: Path) -> list[int]:
    if not directory.exists():
        LOG.warning("Dedup directory does not exist; overlap check disabled: %s", directory)
        return []

    extensions = {".png", ".jpg", ".jpeg", ".webp"}
    paths = sorted(path for path in directory.rglob("*") if path.suffix.lower() in extensions)
    hashes: list[int] = []
    failures = 0

    for path in tqdm(paths, desc="ChartQA train pHash"):
        try:
            with Image.open(path) as image:
                hashes.append(phash_int(image))
        except Exception as exc:  # keep the audit running when one source image is bad
            failures += 1
            LOG.warning("Cannot hash %s: %s", path, exc)

    LOG.info("Loaded %d ChartQA training hashes (%d failures)", len(hashes), failures)
    return hashes


def nearest_hash_distance(value: int, reference: list[int]) -> int | None:
    if not reference:
        return None
    return min((value ^ other).bit_count() for other in reference)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    output_root = Path(args.output_root).resolve()
    image_dir = output_root / "images"
    processed_dir = output_root / "processed" / "chartqapro"
    audit_dir = output_root / "audit"
    image_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = Path(
        hf_hub_download(
            repo_id=args.dataset,
            filename=args.dataset_file,
            repo_type="dataset",
            cache_dir=args.hf_cache,
        )
    )
    LOG.info("Dataset file: %s", parquet_path)

    frame = pd.read_parquet(parquet_path)
    LOG.info("Loaded %d dataset rows", len(frame))

    image_column = find_column(frame, ["image"])
    question_column = find_column(frame, ["Question", "question"])
    try:
        question_type_column = find_column(frame, ["Question Type", "question_type"])
    except KeyError:
        question_type_column = ""

    train_hashes = (
        load_training_hashes(Path(args.dedup_against).resolve())
        if args.dedup_against
        else []
    )

    charts_by_digest: dict[str, dict[str, Any]] = {}
    chart_phashes: dict[str, int] = {}
    pending_queries: list[dict[str, Any]] = []
    unreadable_rows: list[dict[str, Any]] = []

    for row_number, row in tqdm(frame.iterrows(), total=len(frame), desc="ChartQAPro"):
        try:
            image = image_from_value(row[image_column], parquet_path.parent)
        except Exception as exc:
            unreadable_rows.append({"row": int(row_number), "error": str(exc)})
            continue

        digest = pixel_digest(image)
        chart_id = f"chartqapro/{digest[:24]}"

        if digest not in charts_by_digest:
            output_image = image_dir / f"{digest}.png"
            if not output_image.exists():
                image.save(output_image, format="PNG", optimize=True)

            charts_by_digest[digest] = {
                "chart_id": chart_id,
                "positives": [chart_id],
                "source": "chartqapro",
                "split": "test",
                "image_path": str(output_image),
                "title": "ChartQAPro chart",
                "metadata": {},
                "gold_table": "",
            }
            chart_phashes[digest] = phash_int(image)

        text = scalar_text(row[question_column])
        if not text:
            continue

        pending_queries.append(
            {
                "query_id": f"chartqapro/q{len(pending_queries):06d}",
                "chart_id": chart_id,
                "positives": [chart_id],
                "source": "chartqapro",
                "split": "test",
                "text": text,
                "qtype": scalar_text(row[question_type_column]) if question_type_column else "",
                "_digest": digest,
                "_source_row": int(row_number),
            }
        )

    overlap_audit: list[dict[str, Any]] = []
    excluded_digests: set[str] = set()
    for digest, value in tqdm(chart_phashes.items(), desc="Leakage audit"):
        distance = nearest_hash_distance(value, train_hashes)
        excluded = distance is not None and distance <= args.phash_distance
        if excluded:
            excluded_digests.add(digest)
        overlap_audit.append(
            {
                "chart_id": charts_by_digest[digest]["chart_id"],
                "pixel_sha256": digest,
                "nearest_chartqa_train_phash_distance": distance,
                "excluded": excluded,
            }
        )

    charts = [
        chart
        for digest, chart in charts_by_digest.items()
        if digest not in excluded_digests
    ]
    queries = []
    for query in pending_queries:
        if query.pop("_digest") in excluded_digests:
            continue
        query.pop("_source_row", None)
        queries.append(query)

    valid_chart_ids = {chart["chart_id"] for chart in charts}
    queries = [query for query in queries if query["chart_id"] in valid_chart_ids]

    jsonl_write(processed_dir / "charts.jsonl", charts)
    jsonl_write(processed_dir / "queries.jsonl", queries)
    jsonl_write(audit_dir / "overlap_audit.jsonl", overlap_audit)
    jsonl_write(audit_dir / "unreadable_rows.jsonl", unreadable_rows)

    summary = {
        "dataset": args.dataset,
        "dataset_rows": int(len(frame)),
        "unique_charts_before_overlap_filter": len(charts_by_digest),
        "queries_before_overlap_filter": len(pending_queries),
        "excluded_overlapping_charts": len(excluded_digests),
        "final_charts": len(charts),
        "final_queries": len(queries),
        "unreadable_rows": len(unreadable_rows),
        "phash_distance": args.phash_distance,
        "processed_dir": str(processed_dir),
        "image_dir": str(image_dir),
    }
    (audit_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
