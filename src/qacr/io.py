"""Small file helpers shared by every stage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def processed_dir(cfg, source: str) -> Path:
    return Path(cfg.paths.processed) / source


def cache_dir(cfg, source: str) -> Path:
    return Path(cfg.paths.cache) / source


def load_charts(cfg, source: str) -> list[dict]:
    return read_jsonl(processed_dir(cfg, source) / "charts.jsonl")


def load_queries(cfg, source: str) -> list[dict]:
    return read_jsonl(processed_dir(cfg, source) / "queries.jsonl")


def cache_shards(cfg, source: str, name: str) -> list[Path]:
    """The shard files a preprocessing step wrote: <name>.shard<k>.jsonl only.

    The exact pattern matters: other files in the folder that merely start with the
    same name (e.g. deplot_quality.jsonl from the analysis step) must not be read.
    """
    return sorted(cache_dir(cfg, source).glob(f"{name}.shard*.jsonl"))


def load_text_cache(cfg, source: str, name: str, field: str) -> dict[str, str]:
    """Read every shard of a text cache (e.g. deplot.shard0.jsonl) into {chart_id: text}.

    Rows with an "error" key are skipped so failed charts are re-run next time.
    """
    out: dict[str, str] = {}
    for path in cache_shards(cfg, source, name):
        for row in read_jsonl(path):
            if row.get("error"):
                continue
            out[row["chart_id"]] = row[field]
    return out


def done_ids(cfg, source: str, name: str) -> set[str]:
    done: set[str] = set()
    for path in cache_shards(cfg, source, name):
        done.update(r["chart_id"] for r in read_jsonl(path) if not r.get("error"))
    return done


def save_embeddings(cfg, source: str, field: str, ids: list[str], emb: np.ndarray) -> None:
    out = cache_dir(cfg, source) / "emb"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / f"{field}.npy", emb.astype(np.float16))
    with open(out / f"{field}.ids.json", "w") as f:
        json.dump(ids, f)


def load_embeddings(cfg, source: str, field: str) -> tuple[list[str], np.ndarray] | None:
    out = cache_dir(cfg, source) / "emb"
    if not (out / f"{field}.npy").exists():
        return None
    with open(out / f"{field}.ids.json") as f:
        ids = json.load(f)
    return ids, np.load(out / f"{field}.npy").astype(np.float32)


def read_lines(path: str | Path) -> set[str]:
    path = Path(path)
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def shard(items: list, shard_id: int, num_shards: int) -> list:
    """Deterministic split of work so several GPUs / team members can run in parallel."""
    return [x for i, x in enumerate(items) if i % num_shards == shard_id]


def resolve_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"
