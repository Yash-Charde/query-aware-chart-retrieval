"""Re-draw training charts from their data tables, in other chart types and visual styles.

ChartFinder was fine-tuned on 69,166 charts drawn from data tables with Matplotlib, Plotly and
Vega-Lite; our training sources are 43k real-world charts. This step adds a second training source,
`rendered`: every chart with a gold table (ChartQA, Chart-to-Text) is drawn again with Matplotlib,
in one of three style presets that follow the default look of Matplotlib, Plotly and Vega-Lite
(colours, background, grid, fonts), as a bar, horizontal bar, line or pie chart chosen from the data.

    python -m qacr.data.render --source chartqa c2t_statista c2t_pew            # train split only
    python -m qacr.data.dedup --set "sources.train=[chartqa,c2t_statista,c2t_pew,rendered]"

Output: data/processed/rendered/{charts,queries}.jsonl and the images in render.out_dir.
Each rendered chart keeps the title and axis names of its original, records it in
metadata.rendered_from (so a chart and its copies are never each other's negatives), and inherits
the original's queries, except those that refer to the old look (colours, bars, lines, slices...).
Charts excluded by qacr.data.dedup (overlap with CRBench) are never rendered.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..config import base_parser, load_config
from ..io import load_charts, load_queries, processed_dir, read_lines, write_jsonl
from ..preprocess.tables import parse_number, parse_rows
from .schema import make_chart, make_query

log = logging.getLogger(__name__)
SOURCE = "rendered"

STYLES = {
    "matplotlib": {"colors": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"],
                   "axes_bg": "white", "grid": None, "spines": "all", "font": 10, "title_loc": "center"},
    "plotly": {"colors": ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692"],
               "axes_bg": "#E5ECF6", "grid": "white", "spines": "none", "font": 11, "title_loc": "left"},
    "vegalite": {"colors": ["#4c78a8", "#f58518", "#e45756", "#72b7b2", "#54a24b", "#eeca3b", "#b279a2"],
                 "axes_bg": "white", "grid": "#dddddd", "spines": "left-bottom", "font": 9, "title_loc": "left"},
}
# queries about the look of the original chart are wrong for a re-drawn one
_LOOK = re.compile(r"\b(colou?rs?|red|blue|green|orange|yellow|purple|pink|gr[ae]y|black|brown|violet|navy|"
                   r"maroon|cyan|magenta|bars?|lines?|slices?|pie|dots?|segments?|legend|shaded|darkest|lightest)\b",
                   re.I)
_TIME = re.compile(r"^(?:(?:1[6-9]|20)\d\d(?:[/-]\d{1,2})?|q[1-4]\s*\d{2,4}|\d{4}\s*q[1-4]|'?\d{2}|"
                   r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?:\s*'?\d{2,4})?)\*?$", re.I)


def parse_table(table: str | None, max_rows: int = 25):
    """(x header, labels, {series name: values}) from an "a | b" table, or None if it is not plottable."""
    rows = parse_rows(table or "")
    if len(rows) < 3 or len(rows[0]) < 2:
        return None
    header, body = rows[0], [r for r in rows[1:] if r and r[0].strip()][:max_rows]
    if len(body) < 2:
        return None
    series = {}
    for j in range(1, len(header)):
        vals = [parse_number(r[j]) if j < len(r) else None for r in body]
        if sum(v is not None for v in vals) >= max(2, math.ceil(0.7 * len(body))):
            name = header[j].strip() or f"Series {j}"
            series[name] = [np.nan if v is None else v for v in vals]
    if not series or len(series) > 6:
        return None
    return header[0].strip(), [r[0].strip() for r in body], series


def choose_type(labels, series, rng) -> str:
    one = len(series) == 1
    vals = np.array(next(iter(series.values())), dtype=float)
    timeline = sum(bool(_TIME.match(l.replace(" ", ""))) for l in labels) >= 0.8 * len(labels)
    options = {"bar": 1.0, "hbar": 0.5 if not timeline else 0.1, "line": 1.5 if timeline else 0.0}
    if one and len(labels) <= 7 and np.all(np.nan_to_num(vals) >= 0) and np.nansum(vals) > 0 and not timeline:
        options["pie"] = 0.4
    if max(len(l) for l in labels) > 18:
        options["hbar"] += 1.0
    kinds = [k for k, w in options.items() if w > 0]
    w = np.array([options[k] for k in kinds])
    return kinds[rng.choice(len(kinds), p=w / w.sum())]


def _seed(*parts) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def draw(path, title, x_label, y_label, labels, series, kind, style_name, rng) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    st = STYLES[style_name]
    size = [(6.4, 4.8), (8.0, 5.0), (7.0, 4.5), (6.0, 6.0)][rng.integers(4)]
    fig, ax = plt.subplots(figsize=size, dpi=100)
    fig.patch.set_facecolor("white")
    ax.set_facecolor(st["axes_bg"])
    fs = st["font"]
    names, n = list(series), len(labels)
    colors = st["colors"]
    if kind == "pie":
        vals = np.nan_to_num(np.array(series[names[0]], dtype=float))
        ax.pie(vals, labels=labels, colors=colors[: len(vals)] if len(vals) <= len(colors) else None,
               autopct="%1.0f%%" if rng.random() < 0.6 else None, textprops={"fontsize": fs})
        ax.axis("equal")
    else:
        x = np.arange(n)
        width = 0.8 / len(names)
        for k, name in enumerate(names):
            vals = np.array(series[name], dtype=float)
            c = colors[k % len(colors)]
            if kind == "line":
                ax.plot(x, vals, color=c, marker="o" if rng.random() < 0.5 else None, linewidth=2, label=name)
            elif kind == "bar":
                ax.bar(x - 0.4 + width * (k + 0.5), vals, width, color=c, label=name)
            else:
                ax.barh(x - 0.4 + width * (k + 0.5), vals, width, color=c, label=name)
        if kind == "hbar":
            ax.set_yticks(x, labels, fontsize=fs)
            ax.invert_yaxis()
            ax.set_xlabel(y_label, fontsize=fs)
            ax.set_ylabel(x_label, fontsize=fs)
        else:
            rot = 0 if n <= 6 and max(len(l) for l in labels) <= 8 else 45
            ax.set_xticks(x, labels, fontsize=fs, rotation=rot, ha="right" if rot else "center")
            ax.set_xlabel(x_label, fontsize=fs)
            ax.set_ylabel(y_label, fontsize=fs)
        if kind == "bar" and len(names) == 1 and n <= 12 and rng.random() < 0.35:
            for xi, v in zip(x, series[names[0]]):
                if not np.isnan(v):
                    ax.annotate(f"{v:g}", (xi, v), ha="center", va="bottom", fontsize=fs - 1)
        if len(names) > 1:
            ax.legend(fontsize=fs - 1, frameon=style_name == "matplotlib")
        ax.tick_params(labelsize=fs)
        if st["grid"]:
            ax.grid(True, axis="x" if kind == "hbar" else "y", color=st["grid"], linewidth=1)
            ax.set_axisbelow(True)
        for side, sp in ax.spines.items():
            visible = st["spines"] == "all" or (st["spines"] == "left-bottom" and side in ("left", "bottom"))
            sp.set_visible(visible)
            sp.set_color("#888888")
    if title:
        ax.set_title(title, fontsize=fs + 2, loc=st["title_loc"], fontweight="bold" if style_name != "matplotlib"
                     else "normal")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _job(job):
    chart, k, out_dir, max_rows, seed = job
    parsed = parse_table(chart.get("gold_table"), max_rows)
    if parsed is None:
        return None
    x_header, labels, series = parsed
    rng = np.random.default_rng(_seed(seed, chart["chart_id"], k))
    style = list(STYLES)[rng.integers(len(STYLES))]
    kind = choose_type(labels, series, rng)
    md = chart.get("metadata") or {}
    x_label = md.get("x_axis") or x_header
    y_label = md.get("y_axis") or (next(iter(series)) if len(series) == 1 else "")
    cid = f"{SOURCE}/{chart['chart_id']}/r{k}"
    path = Path(out_dir) / (re.sub(r"[^A-Za-z0-9_.-]+", "_", chart["chart_id"]) + f"__r{k}.png")
    try:
        draw(path, chart.get("title") or "", x_label, y_label, labels, series, kind, style, rng)
    except Exception as exc:  # noqa: BLE001  (an odd table should not stop the run)
        log.warning("could not render %s: %s", chart["chart_id"], exc)
        return None
    metadata = {"x_axis": x_label, "y_axis": y_label, "chart_type": kind, "style": style,
                "rendered_from": chart["chart_id"]}
    return make_chart(cid, SOURCE, chart["split"], path, title=chart.get("title") or "", metadata=metadata,
                      gold_table=chart.get("gold_table"))


def inherited_queries(rendered: list[dict], queries_by_chart: dict[str, list[dict]]) -> list[dict]:
    out = []
    for c in rendered:
        k = c["chart_id"].rsplit("/", 1)[1]
        for q in queries_by_chart.get(c["metadata"]["rendered_from"], []):
            if _LOOK.search(q["text"]):
                continue
            out.append(make_query(f"{SOURCE}/{q['query_id']}/{k}", SOURCE, c["split"], q["text"], [c["chart_id"]],
                                  kind=q.get("kind"), extra={"from_query": q["query_id"]}))
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Re-draw training charts from their data tables")
    parser.add_argument("--source", nargs="+", default=None, help="default: render.sources")
    parser.add_argument("--limit", type=int, default=None, help="only N charts per source (smoke test)")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    rc = cfg.render
    excluded = read_lines(Path(cfg.paths.processed) / "excluded_charts.txt")
    if not excluded:
        log.warning("no excluded_charts.txt: run `python -m qacr.data.dedup` first so CRBench overlaps are skipped")
    jobs, queries_by_chart = [], {}
    for source in args.source or rc.sources:
        charts = [c for c in load_charts(cfg, source)
                  if c["split"] in rc.splits and c["chart_id"] not in excluded and c.get("gold_table")]
        charts = charts[: args.limit] if args.limit else charts
        jobs += [(c, k, rc.out_dir, int(rc.max_rows), int(rc.seed)) for c in charts for k in range(int(rc.per_table))]
        for q in load_queries(cfg, source):
            for p in q["positives"]:
                queries_by_chart.setdefault(p, []).append(q)
        log.info("%s: %d charts with tables to render", source, len(charts))
    workers = args.workers or int(rc.workers)
    if workers > 1:
        with Pool(workers) as pool:
            done = pool.map(_job, jobs, chunksize=32)
    else:
        done = [_job(j) for j in jobs]
    rendered = [c for c in done if c is not None]
    queries = inherited_queries(rendered, queries_by_chart)
    out = processed_dir(cfg, SOURCE)
    write_jsonl(out / "charts.jsonl", rendered)
    write_jsonl(out / "queries.jsonl", queries)
    kinds = {}
    for c in rendered:
        key = f"{c['metadata']['style']}/{c['metadata']['chart_type']}"
        kinds[key] = kinds.get(key, 0) + 1
    print(f"rendered {len(rendered)} of {len(jobs)} charts ({len(jobs) - len(rendered)} tables not plottable), "
          f"{len(queries)} inherited queries -> {out}")
    print("style/type counts:", dict(sorted(kinds.items())))


if __name__ == "__main__":
    main()
