"""Find training charts that also appear in CRBench (it reuses Statista and Pew charts).

Two signals: near-identical images (64-bit perceptual hash within a Hamming
distance) and identical normalized titles. Flagged chart ids are written to
data/processed/excluded_charts.txt and are dropped from training and validation.

    python -m qacr.data.dedup
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import cache_dir, load_charts
from .text import normalize_title

log = logging.getLogger(__name__)


def phash_int(path: str) -> int | None:
    import imagehash
    from PIL import Image

    try:
        with Image.open(path) as img:
            return int(str(imagehash.phash(img.convert("RGB"))), 16)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not hash %s: %s", path, exc)
        return None


def hashes_for(cfg, source: str, charts: list[dict]) -> tuple[list[str], np.ndarray]:
    """Perceptual hashes, cached in cache/<source>/phash.json."""
    path = cache_dir(cfg, source) / "phash.json"
    cached = json.loads(path.read_text()) if path.exists() else {}
    for c in tqdm(charts, desc=f"phash {source}"):
        if c["chart_id"] not in cached:
            cached[c["chart_id"]] = phash_int(c["image_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cached))
    ids = [c["chart_id"] for c in charts if cached.get(c["chart_id"]) is not None]
    return ids, np.array([cached[i] for i in ids], dtype=np.uint64)


def near_duplicate_mask(a: np.ndarray, b: np.ndarray, max_dist: int, chunk: int = 512) -> np.ndarray:
    """For each hash in a, is there a hash in b within max_dist bits?"""
    flagged = np.zeros(len(a), dtype=bool)
    if len(a) == 0 or len(b) == 0:
        return flagged
    for i in range(0, len(a), chunk):
        bits = np.bitwise_xor(a[i:i + chunk, None], b[None, :])
        if hasattr(np, "bitwise_count"):
            dist = np.bitwise_count(bits)
        else:
            # NumPy < 2.0: vectorized 64-bit population count.
            bits = bits - ((bits >> 1) & np.uint64(0x5555555555555555))
            bits = (bits & np.uint64(0x3333333333333333)) + ((bits >> 2) & np.uint64(0x3333333333333333))
            bits = (bits + (bits >> 4)) & np.uint64(0x0F0F0F0F0F0F0F0F)
            dist = (bits * np.uint64(0x0101010101010101)) >> 56
        flagged[i:i + chunk] = dist.min(axis=1) <= max_dist
    return flagged


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Flag training charts that overlap with the evaluation set")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    eval_charts = load_charts(cfg, cfg.sources.eval)
    eval_ids, eval_hashes = hashes_for(cfg, cfg.sources.eval, eval_charts)
    eval_titles = {normalize_title(c["title"]) for c in eval_charts} - {""}
    log.info("%d evaluation charts hashed", len(eval_ids))

    excluded, report = set(), {}
    for source in cfg.sources.train:
        charts = load_charts(cfg, source)
        ids, hashes = hashes_for(cfg, source, charts)
        by_image = {cid for cid, f in zip(ids, near_duplicate_mask(hashes, eval_hashes, cfg.dedup.phash_max_distance)) if f}
        by_title = {c["chart_id"] for c in charts if normalize_title(c["title"]) in eval_titles}
        excluded |= by_image | by_title
        report[source] = {"charts": len(charts), "image_matches": len(by_image),
                          "title_matches": len(by_title), "excluded": len(by_image | by_title)}
        log.info("%s: %s", source, report[source])

    out = Path(cfg.paths.processed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "excluded_charts.txt").write_text("\n".join(sorted(excluded)) + "\n")
    (out / "dedup_report.json").write_text(json.dumps(report, indent=2))
    print(f"excluded {len(excluded)} training charts -> {out / 'excluded_charts.txt'}")


if __name__ == "__main__":
    main()
