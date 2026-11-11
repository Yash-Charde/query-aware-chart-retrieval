"""How often does DePlot misread charts? Compares DePlot tables with gold tables.

    python -m qacr.evaluate.deplot_quality --source chartqa --split val

Reports mean number-F1 and the share of charts below an F1 threshold ("misread").
Per-chart scores go to results/analysis/deplot_quality_<source>_<split>.jsonl.
"""
from __future__ import annotations

import numpy as np

from ..config import base_parser, load_config
from pathlib import Path

from ..io import load_charts, load_text_cache, write_jsonl
from ..preprocess.tables import number_f1


def main():
    parser = base_parser("Measure DePlot extraction quality against gold tables")
    parser.add_argument("--source", default="chartqa")
    parser.add_argument("--split", default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    tables = load_text_cache(cfg, args.source, "deplot", "table")
    rows = []
    for c in load_charts(cfg, args.source):
        if c["split"] != args.split or not c.get("gold_table") or c["chart_id"] not in tables:
            continue
        rows.append({"chart_id": c["chart_id"], **number_f1(tables[c["chart_id"]], c["gold_table"])})
    if not rows:
        print("no charts with both a DePlot table and a gold table")
        return
    out = Path(cfg.paths.results) / "analysis" / f"deplot_quality_{args.source}_{args.split}.jsonl"
    write_jsonl(out, rows)
    f1 = np.array([r["f1"] for r in rows])
    print(f"{args.source}/{args.split}: {len(rows)} charts, mean number-F1 {f1.mean():.3f}, "
          f"misread (F1 < {args.threshold}) {100 * (f1 < args.threshold).mean():.1f}% -> {out}")


if __name__ == "__main__":
    main()
