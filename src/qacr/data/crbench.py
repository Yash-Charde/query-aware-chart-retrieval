"""CRBench loader (huggingface.co/datasets/lutaoyan/CRBench), test set only.

Layout of the download in data/raw/CRBench:
  data-0000X-of-00009.arrow    the full corpus: 21,862 rows {image: {bytes, path}, file_name}
  precise.json                 195 content-based queries {group_id: {content_based_query, origin_path,
                               target_image, all_images}}
  fuzzy.json                   131 purpose-based queries {group_id: {purpose_based_query, ...}}
  images_sorted/<group>/k.png  247 groups of 5 visually similar charts (the target + 4 look-alikes)

A query's relevant chart is the corpus chart whose file_name equals the basename of
its origin_path. The group images are matched to corpus charts by their bytes (or,
failing that, a near-identical perceptual hash), which gives every query a 5-chart
candidate set for the look-alike evaluation (RQ2).

    python -m qacr.data.prepare --source crbench   # extracts images to <root>/corpus/ once
    python -m qacr.data.crbench --inspect           # summary of the files
"""
from __future__ import annotations

import glob
import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from ..config import base_parser, load_config
from .schema import make_chart, make_query

log = logging.getLogger(__name__)
SOURCE = "crbench"
QUERY_FILES = (("precise", "precise.json", "content_based_query"),
               ("fuzzy", "fuzzy.json", "purpose_based_query"))


def _arrow_batches(path: str):
    import pyarrow as pa

    with pa.memory_map(path) as src:
        try:
            reader = pa.ipc.open_stream(src)
            for batch in reader:
                yield batch
        except pa.ArrowInvalid:
            reader = pa.ipc.open_file(src)
            for i in range(reader.num_record_batches):
                yield reader.get_batch(i)


def iter_corpus(root: Path):
    """Yield (file_name, png_bytes) for every chart in the arrow files."""
    files = sorted(glob.glob(str(root / "data-*.arrow")))
    if not files:
        raise SystemExit(f"no data-*.arrow files in {root}; run scripts/download_data.sh")
    for f in files:
        for batch in _arrow_batches(f):
            for row in batch.to_pylist():
                image = row["image"] or {}
                name = row.get("file_name") or Path(image.get("path") or "").name
                yield name, image.get("bytes")


def extract_corpus(root: Path, out_dir: Path) -> list[tuple[str, Path]]:
    """Write every corpus image to out_dir once; returns [(unique_name, path)]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: Counter = Counter()
    items, written = [], 0
    for name, data in iter_corpus(root):
        if not name or data is None:
            log.warning("skipping a corpus row without a file name or image bytes")
            continue
        seen[name] += 1
        if seen[name] > 1:  # keep duplicates, but give them distinct names
            stem, suffix = Path(name).stem, Path(name).suffix or ".png"
            name = f"{stem}__dup{seen[name]}{suffix}"
        path = out_dir / name
        if not path.exists():
            path.write_bytes(data)
            written += 1
        items.append((name, path))
    dups = sum(n - 1 for n in seen.values() if n > 1)
    log.info("corpus: %d charts (%d newly extracted, %d duplicate file names renamed)", len(items), written, dups)
    return items


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def match_groups(root: Path, corpus: dict[str, Path], max_phash_dist: int = 2) -> dict[str, dict[str, str | None]]:
    """Map images_sorted/<group>/<k>.png to corpus chart ids (exact bytes first, then pHash)."""
    group_dir = root / "images_sorted"
    if not group_dir.exists():
        log.warning("%s missing: group (look-alike) evaluation will be unavailable", group_dir)
        return {}
    by_hash: dict[str, str] = {}
    for cid, path in corpus.items():
        by_hash.setdefault(_sha1(path), cid)
    groups: dict[str, dict[str, str | None]] = {}
    unmatched: list[tuple[str, str, Path]] = []
    for gdir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
        groups[gdir.name] = {}
        for img in sorted(gdir.glob("*.png")):
            cid = by_hash.get(_sha1(img))
            groups[gdir.name][img.name] = cid
            if cid is None:
                unmatched.append((gdir.name, img.name, img))
    if unmatched:
        from .dedup import phash_int

        log.info("%d group images differ byte-wise from the corpus; matching by perceptual hash", len(unmatched))
        ids = list(corpus)
        hashes = np.array([phash_int(str(corpus[c])) or 0 for c in ids], dtype=np.uint64)
        for g, name, img in unmatched:
            h = phash_int(str(img))
            if h is None:
                continue
            dist = np.bitwise_count(np.bitwise_xor(hashes, np.uint64(h)))
            order = np.argsort(dist, kind="stable")
            best = int(order[0])
            # Accept only a clear, unique winner: groups are look-alike charts by design,
            # so an ambiguous hash match could silently pick the wrong chart.
            unique = len(order) == 1 or dist[order[1]] > dist[best]
            if dist[best] <= max_phash_dist and unique:
                groups[g][name] = ids[best]
    still = sum(1 for g in groups.values() for c in g.values() if c is None)
    total = sum(len(g) for g in groups.values())
    log.info("groups: %d groups, %d of %d images matched to corpus charts", len(groups), total - still, total)
    return groups


def prepare(root: str | Path, cc=None):
    root = Path(root)
    corpus_dir = root / ((cc or {}).get("corpus_dir") or "corpus")
    items = extract_corpus(root, corpus_dir)
    corpus = {f"{SOURCE}/{Path(n).stem}": p for n, p in items}
    by_name = {Path(n).name: f"{SOURCE}/{Path(n).stem}" for n, _ in items}
    charts = [make_chart(cid, SOURCE, "test", p, metadata={"file_name": Path(p).name}) for cid, p in corpus.items()]
    groups = match_groups(root, corpus)

    queries, missing, mismatched, partial = [], 0, 0, 0
    for kind, fname, text_field in QUERY_FILES:
        path = root / fname
        if not path.exists():
            log.warning("missing %s", path)
            continue
        for gid, row in json.loads(path.read_text()).items():
            target = by_name.get(Path(row.get("origin_path") or "").name)
            if target is None:
                missing += 1
                continue
            group = groups.get(str(gid), {})
            target_in_group = group.get((row.get("target_image") or {}).get("filename"))
            if target_in_group and target_in_group != target:
                mismatched += 1
            cands = [group.get(n) for n in row.get("all_images", [])]
            if None in cands or not cands:
                partial += 1
            cands = sorted({c for c in cands if c} | {target})
            queries.append(make_query(
                f"{SOURCE}/{kind}/{gid}", SOURCE, "test", row[text_field], [target], kind=kind,
                extra={"group": str(gid), "candidates": cands if len(cands) > 1 else None},
            ))
    log.info("queries: %s", dict(Counter(q["kind"] for q in queries)))
    if missing:
        log.warning("%d queries name a chart that is not in the corpus and were dropped", missing)
    if mismatched:
        log.warning("%d queries: the group's target image is not the chart named by origin_path", mismatched)
    if partial:
        log.warning("%d queries have an incomplete 5-chart group (some images unmatched)", partial)
    return charts, queries


def inspect(root: str | Path) -> None:
    root = Path(root)
    if not root.exists():
        print(f"{root} does not exist. Run scripts/download_data.sh first.")
        return
    arrows = sorted(glob.glob(str(root / "data-*.arrow")))
    n = sum(1 for _ in iter_corpus(root)) if arrows else 0
    print(f"corpus: {len(arrows)} arrow files, {n} charts")
    for kind, fname, field in QUERY_FILES:
        p = root / fname
        if p.exists():
            d = json.loads(p.read_text())
            first = next(iter(d.values()))
            print(f"{fname}: {len(d)} {kind} queries, e.g. {first[field]!r}")
    gdir = root / "images_sorted"
    if gdir.exists():
        sizes = Counter(len(list(g.glob('*.png'))) for g in gdir.iterdir() if g.is_dir())
        print(f"images_sorted: {sum(sizes.values())} groups, images per group {dict(sizes)}")


def main():
    parser = base_parser("Inspect CRBench")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.inspect:
        inspect(cfg.data.crbench.root)
    else:
        print("Use `python -m qacr.data.prepare --source crbench` to build the files.")


if __name__ == "__main__":
    main()
