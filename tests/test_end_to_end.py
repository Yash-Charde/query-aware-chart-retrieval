"""Whole pipeline on synthetic cached vectors: train -> evaluate -> index.

Half the queries can only be answered from the description vector ("semantic"),
half only from the table vector ("numeric"). A working query gate must learn to
give semantic queries a higher alpha and beat the fixed 50/50 mix.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from qacr.data.schema import make_chart, make_query
from qacr.io import processed_dir, save_embeddings, write_jsonl
from qacr.config import load_config

ROOT = Path(__file__).resolve().parents[1]
D = 32


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _make_source(cfg, source, splits, rng, qtypes):
    charts, queries, ids, sem, tab, qids, qv = [], [], [], [], [], [], []
    for split, n in splits.items():
        u = _unit(rng.normal(size=(n, D)))  # what the chart "means"
        v = _unit(rng.normal(size=(n, D)))  # what the chart's data "says"
        for i in range(n):
            cid = f"{source}/{split}/{i}"
            charts.append(make_chart(cid, source, split, f"{cid}.png", title=f"chart {i}"))
            ids.append(cid)
            sem.append(_unit(u[i] + 0.15 * rng.normal(size=D)))
            tab.append(_unit(v[i] + 0.15 * rng.normal(size=D)))
            numeric = i % 2 == 1
            flag = np.zeros(D)
            flag[-1 if numeric else -2] = 0.8
            base = v[i] if numeric else u[i]
            qid = f"{source}/{split}/q{i}"
            group = None
            if split == "test":  # CRBench-style 5-chart group: the target + 4 others
                others = [j for j in rng.choice(n, size=5, replace=False) if j != i][:4]
                group = sorted([cid] + [f"{source}/{split}/{j}" for j in others])
            queries.append(make_query(qid, source, split, f"query {i}", [cid],
                                      kind="precise" if i % 3 else "fuzzy", extra={"candidates": group}))
            qids.append(qid)
            qv.append(_unit(base + 0.2 * rng.normal(size=D) + flag))
            qtypes[qid] = "numeric" if numeric else "semantic"
    write_jsonl(processed_dir(cfg, source) / "charts.jsonl", charts)
    write_jsonl(processed_dir(cfg, source) / "queries.jsonl", queries)
    save_embeddings(cfg, source, "desc", ids, np.array(sem))
    save_embeddings(cfg, source, "table", ids, np.array(tab))
    save_embeddings(cfg, source, "query", qids, np.array(qv))


def _run(module, cfg_path, *args):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    res = subprocess.run([sys.executable, "-m", module, *args, "--config", str(cfg_path)],
                         cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-3000:]
    return res.stdout


def test_pipeline(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {k: str(tmp_path / k) for k in raw["paths"]}
    raw["sources"] = {"train": ["synth_a", "synth_b"], "eval": "synth_eval"}
    raw["model"].update(proj_dim=32, hidden=64, dropout=0.0)
    raw["train"].update(epochs=8, batch_size=64, lr=3e-3, device="cpu",
                        source_weights={"synth_a": 1.0, "synth_b": 1.0})
    raw["eval"]["qtype_file"] = str(tmp_path / "qtypes.csv")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = load_config(cfg_path)

    rng = np.random.default_rng(0)
    qtypes = {}
    _make_source(cfg, "synth_a", {"train": 400, "val": 100}, rng, qtypes)
    _make_source(cfg, "synth_b", {"train": 400, "val": 100}, rng, qtypes)
    _make_source(cfg, "synth_eval", {"test": 300}, rng, qtypes)
    (tmp_path / "qtypes.csv").write_text("query_id,qtype\n" + "\n".join(f"{k},{v}" for k, v in qtypes.items()))

    for gate in ("fixed", "query_gate"):
        out = _run("qacr.train", cfg_path, "--set", f"model.gate={gate}")
        assert "best val MRR" in out
    ckpts = [str(tmp_path / "runs" / g / "best.pt") for g in ("fixed", "query_gate")]
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "zs_table", "zs_equal", "rrf", "--checkpoints", *ckpts)

    metrics = json.loads((tmp_path / "results" / "synth_eval" / "metrics.json").read_text())
    qg, fixed = metrics["query_gate"], metrics["fixed"]
    alpha = qg["alpha_by_qtype"]
    print(json.dumps({m: round(e["overall"]["mrr"], 3) for m, e in metrics.items()}), alpha)
    assert alpha["semantic"] > alpha["numeric"] + 0.3          # the gate learned which view to trust
    assert qg["overall"]["mrr"] > fixed["overall"]["mrr"]       # and that beats equal weighting
    assert qg["overall"]["mrr"] > metrics["zs_equal"]["overall"]["mrr"]
    assert set(qg["by_kind"]) == {"precise", "fuzzy"}
    assert qg["group"]["n"] == 300 and qg["group"]["top1"] > 0.5            # 5-chart groups (chance 0.2)
    assert "group top1" in (tmp_path / "results" / "synth_eval" / "summary.md").read_text()

    out = _run("qacr.index", cfg_path, "build", "--checkpoint", ckpts[1])
    assert "indexed 300 charts (64-d)" in out
