"""Export CRBench-only metrics from the full-cache ChartQA runs for the demo."""
from __future__ import annotations

import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("zs_desc", "zs_table", "zs_equal", "zs_meta")
VARIANTS = ("smol", "gemma")


def main() -> None:
    output = {
        "protocol": "All eligible cached ChartQA embeddings train; CRBench test only",
        "training_charts": None,
        "training_queries": None,
        "crbench_queries": 326,
        "crbench_charts": 21862,
        "methods": {},
    }
    for variant in VARIANTS:
        name = f"{variant}_query_gate_all_chartqa"
        checkpoint = torch.load(ROOT / "runs" / name / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint.get("selection") != "final_epoch" or not checkpoint["config"]["train"]["use_all_cached_splits"]:
            raise ValueError(f"{name} is not a full-cache, final-epoch checkpoint")
        for field, key in (("training_charts", "train_charts"), ("training_queries", "train_queries")):
            value = checkpoint[key]
            if output[field] is not None and output[field] != value:
                raise ValueError(f"{field} differs across variants")
            output[field] = value
        path = ROOT / "results" / f"{name}_crbench" / "metrics.json"
        if not path.is_file():
            raise FileNotFoundError(path)
        source = json.loads(path.read_text())
        for method in (*METHODS, name):
            if method not in source:
                raise KeyError(f"{method} missing from {path}")
            output["methods"][method] = {
                "overall": source[method]["overall"],
                "group": source[method]["group"],
            }
    path = ROOT / "docs/full_chartqa_crbench_metrics.json"
    path.write_text(json.dumps(output, indent=2) + "\n")
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
