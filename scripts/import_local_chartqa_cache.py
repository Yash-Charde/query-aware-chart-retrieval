"""Import the adjacent project's ChartQA text artifacts into QACR shard caches.

The upstream reader calls semantic shards ``qwen_describe`` regardless of the
actual vision model. Keep variants in separate directories and record the true
model for each row so experiments cannot silently mix their inputs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qacr.preprocess.tables import normalize_deplot


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "smol": "semantics/chartqa",
    "gemma": "semantics_gemma3_12b/chartqa",
}


def read_artifacts(directory: Path) -> dict[str, dict]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    artifacts = {}
    for path in sorted(directory.glob("*.json")):
        row = json.loads(path.read_text())
        stem = row["chart_id"]
        split = (row.get("metadata") or {}).get("source_split")
        if split not in {"train", "val"}:
            raise ValueError(f"unexpected split in {path}")
        chart_id = f"chartqa/{split}/{stem}"
        if chart_id in artifacts:
            raise ValueError(f"duplicate chart ID: {chart_id}")
        artifacts[chart_id] = row
    return artifacts


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=ROOT.parent)
    parser.add_argument("--variants", nargs="+", choices=SOURCES, default=list(SOURCES))
    args = parser.parse_args()
    local_cache = args.local_root.resolve() / "cache"
    tables = read_artifacts(local_cache / "tables/chartqa")
    table_rows = []
    for chart_id, row in sorted(tables.items()):
        table = normalize_deplot(row.get("raw_output") or "")
        if table.strip():
            table_rows.append({"chart_id": chart_id, "table": table,
                               "source_model": row.get("model_identifier")})
    table_path = ROOT / "cache/imported_deplot/chartqa/deplot.shard0.jsonl"
    write_jsonl(table_path, table_rows)
    print(f"DePlot: {len(table_rows)} tables -> {table_path}")

    for variant in args.variants:
        artifacts = read_artifacts(local_cache / SOURCES[variant])
        if set(artifacts) != set(tables):
            missing = len(set(tables) - set(artifacts))
            extra = len(set(artifacts) - set(tables))
            raise ValueError(f"{variant} and DePlot IDs differ: {missing} missing, {extra} extra")
        rows = []
        for chart_id, row in sorted(artifacts.items()):
            value = row.get("parsed_output")
            text = value.strip() if isinstance(value, str) else ""
            if text:
                rows.append({"chart_id": chart_id, "text": text,
                             "source_model": row.get("model_identifier")})
        out = ROOT / "cache/variants" / variant / "chartqa"
        write_jsonl(out / "qwen_describe.shard0.jsonl", rows)
        link = out / "deplot.shard0.jsonl"
        if link.exists() and not link.is_symlink():
            raise FileExistsError(link)
        if not link.is_symlink():
            link.symlink_to("../../../imported_deplot/chartqa/deplot.shard0.jsonl")
        print(f"{variant}: {len(rows)} descriptions -> {out}")

    active = ROOT / "cache/chartqa"
    if not active.exists() and not active.is_symlink():
        active.symlink_to("variants/smol/chartqa", target_is_directory=True)
        print("Active ChartQA variant: smol")


if __name__ == "__main__":
    main()
