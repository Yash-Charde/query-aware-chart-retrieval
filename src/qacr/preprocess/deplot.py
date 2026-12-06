"""Run DePlot once per chart and cache the extracted tables.

Examples:
    python -m qacr.preprocess.deplot --source chartqa

    # Full CRBench, sharded
    python -m qacr.preprocess.deplot \
        --source crbench \
        --shard 0 \
        --num-shards 4

    # Only charts listed in a file
    python -m qacr.preprocess.deplot \
        --source crbench \
        --ids-file data/processed/crbench_group_ids.txt

Output:
    cache/<source>/deplot.shard<k>.jsonl

Rows:
    {"chart_id": "...", "table": "..."}

Re-running skips charts that are already done, so jobs can be restarted.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import append_jsonl, cache_dir, done_ids, resolve_device
from .common import add_shard_args, batched, charts_to_process, load_images
from .tables import normalize_deplot


log = logging.getLogger(__name__)

PROMPT = "Generate underlying data table of the figure below:"


def load_requested_ids(path: str | None) -> set[str] | None:
    """Load chart IDs from a text file, one chart_id per line."""
    if not path:
        return None

    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"IDs file not found: {p}")

    ids = {
        line.strip()
        for line in p.read_text().splitlines()
        if line.strip()
    }

    if not ids:
        raise ValueError(f"No chart IDs found in {p}")

    log.info("Loaded %d requested chart IDs from %s", len(ids), p)

    return ids


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    parser = add_shard_args(
        base_parser("Extract chart tables with DePlot")
    )

    parser.add_argument(
        "--ids-file",
        default=None,
        help=(
            "Optional text file containing one chart_id per line. "
            "Only those charts will be processed."
        ),
    )

    args = parser.parse_args()

    cfg = load_config(args.config, args.set)

    # Existing behavior: obtain charts for source/shard and skip completed IDs.
    todo = charts_to_process(
        cfg,
        args,
        done_ids(cfg, args.source, "deplot"),
    )

    # Optional controlled subset.
    requested_ids = load_requested_ids(args.ids_file)

    if requested_ids is not None:
        before = len(todo)

        todo = [
            chart
            for chart in todo
            if chart["chart_id"] in requested_ids
        ]

        log.info(
            "IDs filter: %d -> %d charts for this shard",
            before,
            len(todo),
        )

    if not todo:
        log.info("No charts left to process.")
        return

    log.info(
        "Processing %d charts for source=%s shard=%s/%s",
        len(todo),
        args.source,
        args.shard,
        args.num_shards,
    )

    import torch
    from transformers import (
        Pix2StructForConditionalGeneration,
        Pix2StructProcessor,
    )

    device = resolve_device(cfg.train.device)

    dtype = (
        torch.bfloat16
        if device == "cuda"
        else torch.float32
    )

    log.info("Device: %s", device)

    processor = Pix2StructProcessor.from_pretrained(
        cfg.deplot.model
    )

    model = (
        Pix2StructForConditionalGeneration
        .from_pretrained(
            cfg.deplot.model,
            torch_dtype=dtype,
        )
        .to(device)
        .eval()
    )

    out_path = (
        cache_dir(cfg, args.source)
        / f"deplot.shard{args.shard}.jsonl"
    )

    log.info("Output: %s", out_path)

    # Avoid materializing all batches with list(...).
    for batch in tqdm(
        batched(todo, cfg.deplot.batch_size),
        desc="deplot",
    ):
        ok, images, errors = load_images(batch)

        rows = list(errors)

        if ok:
            inputs = processor(
                images=images,
                text=[PROMPT] * len(images),
                return_tensors="pt",
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            inputs["flattened_patches"] = (
                inputs["flattened_patches"].to(dtype)
            )

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=cfg.deplot.max_new_tokens,
                )

            texts = processor.batch_decode(
                output,
                skip_special_tokens=True,
            )

            rows += [
                {
                    "chart_id": chart["chart_id"],
                    "table": normalize_deplot(text),
                }
                for chart, text in zip(ok, texts)
            ]

        append_jsonl(out_path, rows)

    log.info(
        "Finished DePlot extraction for %d charts.",
        len(todo),
    )


if __name__ == "__main__":
    main()
