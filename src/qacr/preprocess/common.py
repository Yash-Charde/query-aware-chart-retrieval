"""Shared loop for the offline GPU passes (DePlot, Qwen): resumable and shardable."""
from __future__ import annotations

import logging

from PIL import Image

from ..io import load_charts, read_lines, shard
from pathlib import Path

log = logging.getLogger(__name__)


def add_shard_args(parser):
    parser.add_argument("--source", required=True)
    parser.add_argument("--shard", type=int, default=0, help="this worker's index")
    parser.add_argument("--num-shards", type=int, default=1, help="total parallel workers")
    parser.add_argument("--limit", type=int, default=None, help="only process N charts (for testing)")
    parser.add_argument("--skip-excluded", action="store_true",
                        help="skip charts flagged by qacr.data.dedup (saves GPU time)")
    return parser


def charts_to_process(cfg, args, done: set[str]) -> list[dict]:
    charts = sorted(load_charts(cfg, args.source), key=lambda c: c["chart_id"])
    charts = shard(charts, args.shard, args.num_shards)
    if args.skip_excluded:
        excluded = read_lines(Path(cfg.paths.processed) / "excluded_charts.txt")
        charts = [c for c in charts if c["chart_id"] not in excluded]
    todo = [c for c in charts if c["chart_id"] not in done]
    already = len(charts) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    log.info("%s shard %d/%d: %d charts to process (%d already done, %d in this shard)",
             args.source, args.shard, args.num_shards, len(todo), already, len(charts))
    return todo


def load_images(batch: list[dict]):
    """Open images; returns (ok_charts, images, error_rows)."""
    ok, images, errors = [], [], []
    for c in batch:
        try:
            with Image.open(c["image_path"]) as img:
                images.append(img.convert("RGB"))
            ok.append(c)
        except Exception as exc:  # noqa: BLE001
            errors.append({"chart_id": c["chart_id"], "error": f"image: {exc}"})
    return ok, images, errors


def batched(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]
