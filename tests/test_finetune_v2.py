"""Closing the gap to ChartFinder: generated texts, re-drawn charts, look-alike negatives,
CRBench-style validation, weight interpolation, MRR@10 and the published comparison."""
import json

import numpy as np
import pytest

from qacr.config import load_config
from qacr.io import cache_dir, load_charts, load_queries, processed_dir, read_jsonl, write_jsonl
from test_clip import tiny_clip  # noqa: F401  (pytest fixture)
from test_end_to_end import _run, _unit
from test_finetune import _config, _image_source


# ----------------------------------------------------------------------------- generated texts

def test_generated_text_parsing():
    from qacr.finetune_clip import parse_pqueries, split_insights

    raw = ("1. Visual: A bar chart of sales by region, with the north region far ahead.\n"
           "Line 2 (statistics): Sales rose from 10 to 40 between 2010 and 2020.\n"
           "- (Task): Useful for comparing regional performance.\nok")
    assert split_insights(raw) == ["A bar chart of sales by region, with the north region far ahead.",
                                   "Sales rose from 10 to 40 between 2010 and 2020.",
                                   "Useful for comparing regional performance."]
    pq = parse_pqueries("**Precise:** Sales of the north region from 2010 to 2020\n"
                        "Fuzzy - which region of the company sells the most lately\nnoise line")
    assert pq == {"precise": "Sales of the north region from 2010 to 2020",
                  "fuzzy": "which region of the company sells the most lately"}
    assert parse_pqueries(None) == {} and split_insights("") == []


def _add_generated_texts(cfg, source, charts, gold=True):
    """Insights and precise/fuzzy queries for every chart, and gold tables for the training charts."""
    ins, pq = [], []
    for c in charts:
        i = c["chart_id"].rsplit("/", 1)[1]
        ins.append({"chart_id": c["chart_id"], "text": f"Visual: four bars for chart {i}\nStatistics: bar two is the "
                                                     f"highest in chart {i}\nTask: compare the four groups"})
        pq.append({"chart_id": c["chart_id"], "text": f"Precise: values of the four groups in chart {i}\n"
                                                    f"Fuzzy: which group is biggest in that chart {i}"})
        if gold and c["split"] == "train":
            c["gold_table"] = "Group | Value\n" + "\n".join(f"g{k} | {(k + 1) * (int(i) + 1)}" for k in range(4))
    write_jsonl(processed_dir(cfg, source) / "charts.jsonl", charts)
    write_jsonl(cache_dir(cfg, source) / "qwen_insight.shard0.jsonl", ins)
    write_jsonl(cache_dir(cfg, source) / "qwen_pquery.shard0.jsonl", pq)


def test_chart_texts_uses_generated_texts_and_holds_out_val_queries(tmp_path):
    from qacr.finetune_clip import ChartTexts

    cfg = load_config(_config(tmp_path, ["synthtrain"], "synthtrain"))
    _add_generated_texts(cfg, "synthtrain", _image_source(tmp_path, cfg))
    train = ChartTexts(cfg, ["synthtrain"], "train", set())
    val = ChartTexts(cfg, ["synthtrain"], "val", set())
    assert all(len(t["insight"]) == 3 and len(t["pquery"]) == 2 for t in train.texts)
    assert train.anchor[0].startswith("values of the four groups")          # generated precise query first
    assert not train.style_queries
    # validation: generated queries are evaluation queries, never training text
    assert all(t["pquery"] == [] for t in val.texts)
    assert len(val.style_queries) == 2 * len(val)
    assert {k for _, _, k in val.style_queries} == {"precise", "fuzzy"}
    text, pos, kind = val.style_queries[1]
    assert kind == "fuzzy" and val.ids[pos[0]] == "synthtrain/val/0"


# ----------------------------------------------------------------------------- re-drawn charts

def test_render_table_parsing_and_query_filter():
    from qacr.data.render import choose_type, inherited_queries, parse_table

    parsed = parse_table("Year | Sales | Profit\n2018 | 10 | 2\n2019 | 12 | 3\n2020 | 15 | n/a\n2021 | 18 | 4")
    assert parsed[0] == "Year" and parsed[1] == ["2018", "2019", "2020", "2021"]
    assert list(parsed[2]) == ["Sales", "Profit"] and np.isnan(parsed[2]["Profit"][2])
    assert parse_table("just | a header\n") is None and parse_table("a | b\nx | y\nz | w") is None
    rng = np.random.default_rng(0)
    assert {choose_type(parsed[1], parsed[2], rng) for _ in range(40)} <= {"bar", "line", "hbar"}
    cats = parse_table("Country | Share\nFrance | 10\nSpain | 20\nItaly | 30")
    assert "pie" in {choose_type(cats[1], cats[2], rng) for _ in range(200)}
    rendered = [{"chart_id": "rendered/a/x/r0", "split": "train", "metadata": {"rendered_from": "a/x"}}]
    qs = {"a/x": [{"query_id": "q1", "text": "What is the value of the blue bar?"},
                  {"query_id": "q2", "text": "Which country has the largest share?"}]}
    out = inherited_queries(rendered, qs)
    assert [q["text"] for q in out] == ["Which country has the largest share?"]
    assert out[0]["positives"] == ["rendered/a/x/r0"] and out[0]["query_id"] == "rendered/q2/r0"


def test_render_writes_a_source_and_skips_excluded(tmp_path):
    pytest.importorskip("matplotlib")
    cfg_path = _config(tmp_path, ["synthtrain"], "synthtrain")
    cfg = load_config(cfg_path)
    _add_generated_texts(cfg, "synthtrain", _image_source(tmp_path, cfg))
    out = _run("qacr.data.render", cfg_path, "--source", "synthtrain", "--workers", "1",
               "--set", f"render.out_dir={tmp_path / 'rendered'}", "render.per_table=2")
    charts = load_charts(cfg, "rendered")
    assert len(charts) == 2 * 23 and "rendered 46 of 46" in out          # 24 train charts, 1 excluded
    assert all(c["metadata"]["rendered_from"] != "synthtrain/train/23" for c in charts)
    assert {c["split"] for c in charts} == {"train"}
    from PIL import Image
    with Image.open(charts[0]["image_path"]) as im:
        assert im.size[0] >= 400
    qs = load_queries(cfg, "rendered")
    assert len(qs) == 46 and qs[0]["positives"][0].startswith("rendered/synthtrain/train/")
    # a chart and its copies are related: never each other's negatives
    from qacr.finetune_clip import ChartTexts
    data = ChartTexts(cfg, ["synthtrain", "rendered"], "train", set())
    i, j = data.ids.index("synthtrain/train/0"), data.ids.index("rendered/synthtrain/train/0/r1")
    assert (i, j) in data.relevant_pairs() and (j, i) in data.relevant_pairs()


# ----------------------------------------------------------------------------- look-alikes and validation

class _HN(dict):
    __getattr__ = dict.get


def test_lookalike_mining_and_groups():
    from types import SimpleNamespace

    from qacr.finetune_clip import build_groups, mine_hard_negatives, val_metrics

    rng = np.random.default_rng(0)
    n = 10
    base = _unit(rng.normal(size=(1, 8)))
    img = _unit(np.concatenate([base + 0.05 * rng.normal(size=(6, 8)),          # 0-5: look-alikes
                                rng.normal(size=(4, 8))]))                      # 6-9: unrelated
    class Data(SimpleNamespace):
        def __len__(self):
            return n

    data = Data(titles=[f"t{i}" for i in range(n)], ids=[f"c{i}" for i in range(n)], srcs=["s"] * n,
                style_queries=[("q precise", [0], "precise"), ("q fuzzy", [0], "fuzzy"), ("q other", [7], "fuzzy")],
                queries=[])
    hn = _HN(rank_min=1, rank_max=9, pool=10, phash_max_distance=4)
    negs, stats = mine_hard_negatives(img, img, data, hn, None, {(0, 1)}, "cpu", min_sim=0.9)
    assert set(negs[0].tolist()) == {2, 3, 4, 5}                   # look-alikes only; 1 is related
    assert stats["hn/skipped_below_min_sim"] > 0 and stats["hn/skipped_relevant"] == 1
    groups = build_groups(img, data, None, {(0, 1)}, "cpu", size=4, min_cos=0.9)
    assert set(groups) == {0} and set(groups[0].tolist()) == {2, 3, 4, 5}   # chart 7 has no look-alikes
    # the target wins its group for the precise query, loses it for the fuzzy one
    q = np.stack([img[0], 0.2 * img[0] + img[3], img[7]])
    m = val_metrics(img, np.zeros((0, 8)), _unit(q), data, groups)
    assert m["group_queries"] == 2 and m["group_top1"] == 0.5
    assert m["style_queries"] == 3 and 0 < m["style_ndcg@10"] <= 1 and "style_fuzzy_ndcg@10" in m


def test_finetune_with_generated_texts_rendered_charts_and_lookalikes(tmp_path, tiny_clip):  # noqa: F811
    pytest.importorskip("matplotlib")
    cfg_path = _config(tmp_path, ["synthtrain"], "synthtrain")
    cfg = load_config(cfg_path)
    _add_generated_texts(cfg, "synthtrain", _image_source(tmp_path, cfg))
    _run("qacr.data.render", cfg_path, "--source", "synthtrain", "--workers", "1",
         "--set", f"render.out_dir={tmp_path / 'rendered'}")
    common = ["finetune.epochs=2", "finetune.batch_size=8", "finetune.num_workers=0", "finetune.eval_batch_size=8",
              "finetune.lr=1e-4", "finetune.gradient_checkpointing=false", f"finetune.model={tiny_clip}"]
    _run("qacr.finetune_clip", cfg_path, "--set", *common, "finetune.run_name=v2",
         "finetune.sources=[synthtrain, rendered]", "finetune.val_sources=[synthtrain]",
         "finetune.text_weights.insight=0.3", "finetune.text_weights.pquery=0.3",
         "finetune.select_metric=style_ndcg@10", "finetune.val_group_min_cos=-1.0",
         "finetune.hard_negatives.mine=image", "finetune.hard_negatives.rank_min=1",
         "finetune.hard_negatives.image_min_cos=-1.0", "finetune.hard_negatives.start_epoch=0")
    log = read_jsonl(tmp_path / "runs" / "v2" / "log.jsonl")
    assert [r["epoch"] for r in log] == [-1, 0, 1] and log[0]["select_metric"] == "style_ndcg@10"
    assert log[0]["val/charts"] == 12 and log[0]["val/style_queries"] == 24        # val: original charts only
    assert log[0]["val/group_queries"] > 0 and 0 <= log[0]["val/group_top1"] <= 1
    assert all(r["hn/mode"] == "image" and r["hard_negatives_per_batch"] > 0 for r in log[1:])
    cfg_saved = json.loads((tmp_path / "runs" / "v2" / "config.json").read_text())
    assert cfg_saved["finetune"]["sources"] == ["synthtrain", "rendered"]
    # a selection metric that needs generated queries fails clearly without them
    for f in (cache_dir(cfg, "synthtrain")).glob("qwen_pquery*"):
        f.unlink()
    with pytest.raises(AssertionError, match="select_metric=style_ndcg@10 is not available"):
        _run("qacr.finetune_clip", cfg_path, "--set", *common, "finetune.run_name=v2b",
             "finetune.select_metric=style_ndcg@10")


def test_weight_interpolation(tmp_path, tiny_clip):  # noqa: F811
    import torch

    from qacr.encode.clip import load_dual_encoder
    from qacr.interpolate_clip import mix_state

    cfg_path = _config(tmp_path, ["synthtrain"], "synthtrain")
    cfg = load_config(cfg_path)
    _add_generated_texts(cfg, "synthtrain", _image_source(tmp_path, cfg), gold=False)
    _run("qacr.finetune_clip", cfg_path, "--set", f"finetune.model={tiny_clip}", "finetune.run_name=ft",
         "finetune.epochs=1", "finetune.batch_size=8", "finetune.num_workers=0", "finetune.eval_batch_size=8",
         "finetune.lr=1e-3", "finetune.gradient_checkpointing=false", "finetune.hard_negatives.enabled=false")
    tuned = tmp_path / "runs" / "ft" / "best"
    out = _run("qacr.interpolate_clip", cfg_path, "--finetuned", str(tuned), "--alphas", "0", "0.5", "1",
               "--out", "wise", "--set", f"finetune.model={tiny_clip}", "finetune.select_metric=style_ndcg@10",
               "finetune.num_workers=0", "finetune.eval_batch_size=8", "finetune.val_group_min_cos=-1.0")
    assert "best by val style_ndcg@10" in out
    report = json.loads((tmp_path / "runs" / "wise_val.json").read_text())
    assert set(report["mixes"]) == {"start", "wise_a0", "wise_a0.5", "wise_a1"}
    assert sum(m["best"] for m in report["mixes"].values()) == 1
    start, ft = load_dual_encoder(tiny_clip)[0].state_dict(), load_dual_encoder(str(tuned))[0].state_dict()
    a0, a1 = (load_dual_encoder(str(tmp_path / "runs" / n))[0].state_dict() for n in ("wise_a0", "wise_a1"))
    half = load_dual_encoder(str(tmp_path / "runs" / "wise_a0.5"))[0].state_dict()
    k = "text_projection.weight"
    assert torch.allclose(a0[k], start[k]) and torch.allclose(a1[k], ft[k])
    assert torch.allclose(half[k], 0.5 * (start[k] + ft[k]), atol=1e-6)
    assert torch.allclose(mix_state([start, ft], [0.5, 0.5])[k], half[k], atol=1e-6)
    # the starting model's validation row equals the a=0 mix
    assert report["mixes"]["start"]["style_ndcg@10"] == pytest.approx(report["mixes"]["wise_a0"]["style_ndcg@10"])


# ----------------------------------------------------------------------------- reporting

def test_mrr_at_10_and_published_comparison(tmp_path, capsys):
    from qacr.evaluate.metrics import query_metrics
    from qacr.evaluate.published import main as published_main, published

    m = query_metrics(list(range(20)), {11: 1.0})
    assert m["mrr"] == pytest.approx(1 / 12) and m["mrr@10"] == 0.0
    assert query_metrics([3, 1], {1: 1.0})["mrr@10"] == 0.5
    overall = published("overall")
    assert overall["ndcg@10"] == pytest.approx((66.90 * 195 + 61.40 * 131) / 326)
    entry = {"overall": {"recall@1": .5, "recall@5": .8, "recall@10": .9, "mrr@10": .6, "ndcg@10": .7},
             "by_kind": {"precise": {"recall@1": .5, "recall@5": .8, "recall@10": .9, "mrr@10": .6, "ndcg@10": .7}}}
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"zs_x": entry}))
    published_main([str(path), "zs_x"])
    out = capsys.readouterr().out
    assert "| precise | zs_x | 50.0 (+2.8)" in out and "| fuzzy | zs_x |" in out


def test_significance_by_kind(tmp_path):
    from test_end_to_end import ROOT
    import subprocess
    import sys

    rows_a = [{"query_id": f"q{i}", "kind": "fuzzy" if i % 2 else "precise", "ndcg@10": float(i % 2)} for i in range(40)]
    rows_b = [{"query_id": f"q{i}", "kind": "fuzzy" if i % 2 else "precise", "ndcg@10": 0.0} for i in range(40)]
    write_jsonl(tmp_path / "a.jsonl", rows_a)
    write_jsonl(tmp_path / "b.jsonl", rows_b)
    res = subprocess.run([sys.executable, "-m", "qacr.evaluate.significance", str(tmp_path / "a.jsonl"),
                          str(tmp_path / "b.jsonl"), "--kind", "fuzzy", "--n", "200"],
                         cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src")}, capture_output=True, text=True)
    assert "on 20 queries: A - B = 1.0000" in res.stdout, res.stderr
