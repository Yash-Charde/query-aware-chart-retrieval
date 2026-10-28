"""CRBench loader (huggingface.co/datasets/lutaoyan/CRBench, test set only).

The exact file layout of the Hugging Face release was not checked when this was
written, so the loader is driven by field names in configs/default.yaml
(data.crbench.*). Step 1 of the README walks through filling them in:

    python -m qacr.data.crbench --inspect     # prints the files and first rows
    # edit data.crbench.* in configs/default.yaml
    python -m qacr.data.prepare --source crbench

If the release stores images inside parquet files instead of a folder, add a
small extraction step here that writes them to <root>/images and set charts_dir.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..config import base_parser, load_config
from .schema import make_chart, make_query

log = logging.getLogger(__name__)
SOURCE = "crbench"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def _read_table(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if suffix == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):  # {"queries": [...]} or {id: row}
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [dict(v, _key=k) for k, v in data.items()]
        return data
    if suffix == ".csv":
        return pd.read_csv(path).to_dict("records")
    if suffix == ".parquet":
        return pd.read_parquet(path).to_dict("records")
    raise ValueError(f"Unsupported queries file type: {path}")


def inspect(root: str | Path, max_files: int = 40) -> None:
    root = Path(root)
    if not root.exists():
        print(f"{root} does not exist. Run scripts/download_data.sh first.")
        return
    files = [p for p in sorted(root.rglob("*")) if p.is_file() and ".git" not in p.parts]
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    others = [p for p in files if p.suffix.lower() not in IMAGE_EXTS]
    print(f"{len(files)} files: {len(images)} images, {len(others)} other")
    if images:
        folders = pd.Series([str(p.parent.relative_to(root)) for p in images]).value_counts()
        print("image folders:\n" + folders.head(10).to_string())
    for p in others[:max_files]:
        print(f"\n== {p.relative_to(root)} ({p.stat().st_size:,} bytes)")
        if p.suffix.lower() in {".json", ".jsonl", ".csv", ".parquet"}:
            try:
                rows = _read_table(p)
                print(f"{len(rows)} rows; first row:")
                first = {k: (str(v)[:200]) for k, v in dict(rows[0]).items()} if rows else {}
                print(json.dumps(first, indent=2, ensure_ascii=False))
            except Exception as exc:  # noqa: BLE001 - inspection should never crash
                print(f"(could not parse: {exc})")


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("["):
            try:
                return [str(v) for v in json.loads(value)]
            except json.JSONDecodeError:
                pass
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    try:  # numpy arrays from parquet
        return [str(v) for v in list(value)]
    except TypeError:
        return [str(value)]


def prepare(root: str | Path, cc) -> tuple[list[dict], list[dict]]:
    root = Path(root)
    required = ["queries_file", "charts_dir", "query_text_field", "positives_field"]
    missing = [k for k in required if not cc.get(k)]
    if missing:
        raise SystemExit(
            f"Set data.crbench.{', data.crbench.'.join(missing)} in the config first. "
            "Run `python -m qacr.data.crbench --inspect` to see the files."
        )
    charts_dir = root / cc["charts_dir"]
    images = sorted(p for p in charts_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    charts, by_key = [], {}
    for p in images:
        rel = p.relative_to(charts_dir).with_suffix("").as_posix()
        chart_id = f"{SOURCE}/{rel}"
        charts.append(make_chart(chart_id, SOURCE, "test", p))
        for key in {rel, p.stem, p.name}:  # positives may be given as name, stem or path
            by_key[key] = chart_id

    queries, unmatched = [], 0
    for i, row in enumerate(_read_table(root / cc["queries_file"])):
        positives = []
        for ref in _as_list(row.get(cc["positives_field"])):
            ref_path = Path(ref)
            for key in (ref, ref_path.stem, ref_path.name, ref_path.with_suffix("").as_posix()):
                if key in by_key:
                    positives.append(by_key[key])
                    break
            else:
                unmatched += 1
        qid_field = cc.get("query_id_field")
        qid = f"{SOURCE}/{row[qid_field] if qid_field else i}"
        kind = str(row.get(cc["query_kind_field"])) if cc.get("query_kind_field") else None
        queries.append(make_query(qid, SOURCE, "test", str(row[cc["query_text_field"]]),
                                  sorted(set(positives)), kind=kind))
    if unmatched:
        log.warning("%d positive references did not match any image; check positives_field", unmatched)
    no_pos = sum(1 for q in queries if not q["positives"])
    if no_pos:
        log.warning("%d of %d queries have no matched positive chart", no_pos, len(queries))
    return charts, queries


def main():
    parser = base_parser("Inspect or prepare CRBench")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    if args.inspect:
        inspect(cfg.data.crbench.root)
    else:
        print("Use `python -m qacr.data.prepare --source crbench` to build the files.")


if __name__ == "__main__":
    main()
