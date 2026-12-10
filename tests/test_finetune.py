"""Fine-tuning the CLIP-style model (with and without hard negatives) and the query-aware fusion gate."""
import json

import numpy as np
import pytest
import yaml

from qacr.config import load_config
from qacr.data.schema import make_chart, make_query
from qacr.io import cache_dir, processed_dir, save_embeddings, write_jsonl
from test_clip import tiny_clip  # noqa: F401  (pytest fixture)
from test_end_to_end import ROOT, _run, _unit

D = 16


def _config(tmp_path, train_sources, eval_source):
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {k: str(tmp_path / k) for k in raw["paths"]}
    raw["sources"] = {"train": train_sources, "eval": eval_source}
    raw["train"]["device"] = "cpu"
    raw["eval"]["qtype_file"] = str(tmp_path / "none.csv")
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _image_source(tmp_path, cfg, source="synthtrain", n_train=24, n_val=12):
    """Charts with real (tiny) images, descriptions, titles, queries and perceptual hashes."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(0)
    charts, queries, descs, phash = [], [], [], {}
    for split, n in (("train", n_train), ("val", n_val)):
        for i in range(n):
            cid = f"{source}/{split}/{i}"
            path = tmp_path / "img" / f"{split}_{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im = Image.new("RGB", (64, 48), "white")
            d = ImageDraw.Draw(im)
            for k in range(4):
                h = int(rng.integers(5, 40))
                d.rectangle([8 + 12 * k, 46 - h, 16 + 12 * k, 46], fill=(int(rng.integers(0, 255)), 80, 160))
            im.save(path)
            # two charts share a title on purpose (must never be each other's hard negative)
            title = "shared title" if i in (0, 1) else f"chart {i} of {split}"
            charts.append(make_chart(cid, source, split, path, title=title, metadata={"x_axis": "year"}))
            queries.append(make_query(f"{cid}/q", source, split, f"query about chart {i}", [cid]))
            descs.append({"chart_id": cid, "text": f"a bar chart number {i} with four bars"})
            phash[cid] = int(rng.integers(0, 2**62))
    # chart 2 and 3 are near-duplicate images (distance 0)
    phash[f"{source}/train/3"] = phash[f"{source}/train/2"]
    write_jsonl(processed_dir(cfg, source) / "charts.jsonl", charts)
    write_jsonl(processed_dir(cfg, source) / "queries.jsonl", queries)
    write_jsonl(cache_dir(cfg, source) / "qwen_describe.shard0.jsonl", descs)
    (cache_dir(cfg, source) / "phash.json").write_text(json.dumps(phash))
    (processed_dir(cfg, source).parent / "excluded_charts.txt").write_text(f"{source}/train/{n_train - 1}\n")
    return charts


@pytest.mark.parametrize("hard_negatives", [True, False])
def test_finetune_runs_and_saves_a_loadable_model(tmp_path, tiny_clip, hard_negatives):  # noqa: F811
    cfg_path = _config(tmp_path, ["synthtrain"], "synthtrain")
    cfg = load_config(cfg_path)
    _image_source(tmp_path, cfg)
    name = "ft_hn" if hard_negatives else "ft_nohn"
    _run("qacr.finetune_clip", cfg_path, "--set", f"finetune.model={tiny_clip}", f"finetune.run_name={name}",
         "finetune.epochs=2", "finetune.batch_size=8", "finetune.num_workers=0", "finetune.eval_batch_size=8",
         "finetune.lr=1e-4", "finetune.gradient_checkpointing=false",
         f"finetune.hard_negatives.enabled={str(hard_negatives).lower()}", "finetune.hard_negatives.rank_min=1",
         "finetune.hard_negatives.rank_max=10", "finetune.hard_negatives.per_query=1")
    run = tmp_path / "runs" / name
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [-1, 0, 1]                    # zero-shot row, then each epoch
    assert all(np.isfinite(r["train_loss"]) for r in log[1:])
    assert log[0]["val/charts"] == 12 and log[0]["val/queries"] == 12
    if hard_negatives:
        assert "hn/charts_with_negatives" in log[2] and log[2]["hard_negatives_per_batch"] > 0
        assert "hn/charts_with_negatives" not in log[1]               # epoch 0: in-batch negatives only
    else:
        assert all("hn/charts_with_negatives" not in r for r in log)
        assert log[2]["hard_negatives_per_batch"] == 0
    # the saved model plugs straight into the CLIP encoder and the evaluation
    out = _run("qacr.encode.clip", cfg_path, "--source", "synthtrain",
               "--set", f"clip.model={run / 'best'}", "clip.name=lcft")
    assert "synthtrain/lcft_image: 36 vectors" in out           # all 36 charts, both splits


def test_hard_negative_mining_filters():
    from types import SimpleNamespace

    from qacr.finetune_clip import mine_hard_negatives, plan_epoch

    n = 12
    data = SimpleNamespace(titles=["same", "same"] + [f"t{i}" for i in range(2, n)])
    data.__len__ = lambda: n
    rng = np.random.default_rng(0)
    img = _unit(rng.normal(size=(n, 8))).astype(np.float32)
    anchor = img.copy()
    anchor[0] = _unit(img[1] + 0.01)                                   # chart 1 is the top match for chart 0
    hashes = rng.integers(0, 2**62, size=n).astype(np.uint64)
    hashes[3] = hashes[0]                                              # chart 3 is a near-duplicate of chart 0
    hn = {"rank_min": 1, "rank_max": 11, "pool": 20, "phash_max_distance": 4}

    class HN(dict):
        __getattr__ = dict.get

    class Data:
        titles = data.titles

        def __len__(self):
            return n

    negs, stats = mine_hard_negatives(img, anchor, Data(), HN(hn), (hashes, np.ones(n, bool)), {(0, 5)}, "cpu")
    assert 1 not in negs[0] and 3 not in negs[0] and 5 not in negs[0] and 0 not in negs[0]
    assert stats["hn/skipped_same_title"] >= 1 and stats["hn/skipped_near_duplicate"] >= 1
    assert stats["hn/skipped_relevant"] >= 1
    plans = plan_epoch(n, 4, negs, 1, rng)
    for pos, extra in plans:
        assert len(set(pos) | set(extra)) == len(pos) + len(extra)    # a hard negative is never also a positive


def test_direct_resize_keeps_the_whole_chart(tiny_clip):  # noqa: F811
    from PIL import Image
    from transformers import AutoProcessor

    from qacr.encode.clip import ImageTransform

    proc = AutoProcessor.from_pretrained(tiny_clip)
    wide = Image.new("RGB", (120, 30), "white")
    for x in range(0, 6):                                              # red strip at the far left edge
        for y in range(30):
            wide.putpixel((x, y), (255, 0, 0))
    direct = ImageTransform(proc, "direct")(wide)
    crop = ImageTransform(proc, "crop")(wide)
    assert direct.shape == crop.shape == (3, 30, 30)
    red = lambda a: (a[0, :, 0] > a[1, :, 0] + 1).mean()  # noqa: E731
    assert red(direct) > 0.9 and red(crop) < 0.1                      # crop cuts the edge off, resize keeps it


def _vector_source(cfg, source, split, n, rng, image_helps):
    """Charts whose description vectors help half the queries and image vectors the other half."""
    ids = [f"{source}/{split}/{i}" for i in range(n)]
    target = _unit(rng.normal(size=(n, D)))
    desc, img, qb, qi = [], [], [], []
    queries = []
    for i, cid in enumerate(ids):
        visual = image_helps and i % 2 == 0
        flag = np.zeros(D)
        flag[0] = 3.0 if visual else -3.0                              # the query vector "says" its type
        desc.append(_unit(target[i] + (2.0 if visual else 0.2) * rng.normal(size=D)))
        img.append(_unit(target[i] + (0.2 if visual else 2.0) * rng.normal(size=D)))
        qb.append(_unit(np.concatenate([target[i] + 0.2 * rng.normal(size=D), flag])))
        qi.append(_unit(target[i] + 0.2 * rng.normal(size=D)))
        queries.append(make_query(f"{cid}/q", source, split, f"query {i}", [cid]))
    desc = np.concatenate([np.array(desc), np.zeros((n, D))], axis=1)
    write_jsonl(processed_dir(cfg, source) / "charts.jsonl", [make_chart(c, source, split, f"{c}.png") for c in ids])
    write_jsonl(processed_dir(cfg, source) / "queries.jsonl", queries)
    save_embeddings(cfg, source, "desc", ids, _unit(desc))
    save_embeddings(cfg, source, "table", ids, _unit(rng.normal(size=(n, 2 * D))))
    save_embeddings(cfg, source, "query", [q["query_id"] for q in queries], np.array(qb))
    save_embeddings(cfg, source, "lcft_image", ids, np.array(img))
    save_embeddings(cfg, source, "lcft_query", [q["query_id"] for q in queries], np.array(qi))


def test_fusion_gate_learns_per_query_alpha(tmp_path):
    cfg_path = _config(tmp_path, ["gtrain"], "geval")
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(0)
    _vector_source(cfg, "gtrain", "val", 400, rng, image_helps=True)
    _vector_source(cfg, "geval", "test", 200, rng, image_helps=True)
    (processed_dir(cfg, "gtrain").parent / "excluded_charts.txt").write_text("")
    for mode in ("query", "global"):
        _run("qacr.fusion_gate", cfg_path, "--set", "fusion.image=lcft", f"fusion.mode={mode}", "fusion.epochs=40")
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "zs_lcft", "zs_lcft_desc",
         "--gates", str(tmp_path / "runs" / "fusion_lcft_query" / "gate.pt"),
         str(tmp_path / "runs" / "fusion_lcft_global" / "gate.pt"))
    metrics = json.loads((tmp_path / "results" / "geval" / "metrics.json").read_text())
    mrr = {m: e["overall"]["mrr"] for m, e in metrics.items()}
    assert {"fusion_lcft_query", "fusion_lcft_global", "zs_desc", "zs_lcft", "zs_lcft_desc"} <= set(mrr)
    # per-query alpha beats one alpha for everyone, which beats either view alone
    assert mrr["fusion_lcft_query"] > mrr["fusion_lcft_global"] > max(mrr["zs_desc"], mrr["zs_lcft"])
    rows = [json.loads(line) for line in
            (tmp_path / "results" / "geval" / "per_query" / "fusion_lcft_query.jsonl").read_text().splitlines()]
    a_visual = np.mean([r["alpha"] for i, r in enumerate(rows) if i % 2 == 0])
    a_text = np.mean([r["alpha"] for i, r in enumerate(rows) if i % 2 == 1])
    assert a_visual < 0.5 < a_text                                     # trusts the image for "visual" queries
