"""CLIP image-text baseline: evaluation methods on synthetic vectors, and the encoder on a tiny model."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from qacr.config import load_config
from qacr.data.schema import make_chart, make_query
from qacr.io import processed_dir, save_embeddings, write_jsonl
from test_end_to_end import ROOT, _run, _unit

D = 16


def _setup(tmp_path, with_clip=True, n=200):
    raw = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    raw["paths"] = {k: str(tmp_path / k) for k in raw["paths"]}
    raw["sources"] = {"train": [], "eval": "synth"}
    raw["train"]["device"] = "cpu"
    raw["eval"]["qtype_file"] = str(tmp_path / "none.csv")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))
    cfg = load_config(cfg_path)

    rng = np.random.default_rng(0)
    target = _unit(rng.normal(size=(n, D)))
    ids = [f"synth/test/{i}" for i in range(n)]
    qids = [f"synth/test/q{i}" for i in range(n)]
    charts = [make_chart(c, "synth", "test", f"{c}.png") for c in ids]
    queries = []
    for i, q in enumerate(qids):
        others = [j for j in rng.choice(n, size=5, replace=False) if j != i][:4]
        queries.append(make_query(q, "synth", "test", f"query {i}", [ids[i]], kind="precise",
                                  extra={"candidates": sorted([ids[i]] + [ids[j] for j in others])}))
    write_jsonl(processed_dir(cfg, "synth") / "charts.jsonl", charts)
    write_jsonl(processed_dir(cfg, "synth") / "queries.jsonl", queries)
    noisy = lambda s: _unit(target + s * rng.normal(size=target.shape) / np.sqrt(D))  # noqa: E731
    # Description and image views are both informative but noisy in independent ways.
    save_embeddings(cfg, "synth", "desc", ids, noisy(1.0))
    save_embeddings(cfg, "synth", "table", ids, _unit(rng.normal(size=(n, D))))
    save_embeddings(cfg, "synth", "query", qids, noisy(0.3))
    if with_clip:
        # different dimension than BGE on purpose: CLIP vectors live in their own space
        proj = rng.normal(size=(D, 24))
        save_embeddings(cfg, "synth", "clip_image", ids, _unit(noisy(1.0) @ proj))
        save_embeddings(cfg, "synth", "clip_query", qids, _unit(noisy(0.3) @ proj))
    return cfg_path


def test_clip_methods(tmp_path):
    cfg_path = _setup(tmp_path)
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "zs_clip", "zs_clip_desc", "rrf_clip_desc")
    metrics = json.loads((tmp_path / "results" / "synth" / "metrics.json").read_text())
    mrr = {m: e["overall"]["mrr"] for m, e in metrics.items()}
    assert set(mrr) == {"zs_desc", "zs_clip", "zs_clip_desc", "rrf_clip_desc"}
    assert mrr["zs_clip"] > 0.1                                  # far above chance (~0.03 for 200 charts)
    assert mrr["zs_clip_desc"] > max(mrr["zs_clip"], mrr["zs_desc"])   # two independent views help
    assert metrics["zs_clip"]["group"]["n"] == 200
    assert "zs_clip_desc" in (tmp_path / "results" / "synth" / "summary.md").read_text()


def test_clip_methods_skipped_when_not_encoded(tmp_path):
    cfg_path = _setup(tmp_path, with_clip=False)
    _run("qacr.evaluate.run", cfg_path)                          # default method list includes the CLIP ones
    metrics = json.loads((tmp_path / "results" / "synth" / "metrics.json").read_text())
    assert "zs_desc" in metrics and not any("clip" in m for m in metrics)


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


@pytest.fixture(scope="module")
def tiny_clip(tmp_path_factory):
    """A randomly initialized, very small CLIP saved locally (no download needed)."""
    transformers = pytest.importorskip("transformers")
    out = tmp_path_factory.mktemp("tiny_clip")
    chars = sorted(set(_bytes_to_unicode()))
    vocab = {t: i for i, t in enumerate(chars + [c + "</w>" for c in chars] + ["<|startoftext|>", "<|endoftext|>"])}
    (out / "vocab.json").write_text(json.dumps(vocab))
    (out / "merges.txt").write_text("#version: 0.2\n")
    tok = transformers.CLIPTokenizer(vocab_file=str(out / "vocab.json"), merges_file=str(out / "merges.txt"))
    cfg = transformers.CLIPConfig(
        text_config=dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=37, num_hidden_layers=2,
                         num_attention_heads=4, max_position_embeddings=77,
                         bos_token_id=vocab["<|startoftext|>"], eos_token_id=vocab["<|endoftext|>"]),
        vision_config=dict(hidden_size=32, intermediate_size=37, num_hidden_layers=2, num_attention_heads=4,
                           image_size=30, patch_size=10),
        projection_dim=16)
    transformers.CLIPModel(cfg).save_pretrained(out)
    image_proc = transformers.CLIPImageProcessor(size={"shortest_edge": 30}, crop_size={"height": 30, "width": 30})
    transformers.CLIPProcessor(image_processor=image_proc, tokenizer=tok).save_pretrained(out)
    return str(out)


def test_clip_encoder_matches_full_model(tiny_clip):
    import torch
    from PIL import Image
    from qacr.encode.clip import CLIPEncoder

    enc = CLIPEncoder(tiny_clip, "cpu", resize="crop")   # same pipeline as the processor, to compare exactly
    texts = ["a bar chart of sales", "a line chart " * 60]
    imgs = [Image.new("RGB", (60, 40), "white"), Image.new("RGB", (20, 90), "red")]
    t, v = enc.encode_texts(texts, show_progress=False), enc.encode_images(imgs)
    assert t.shape == v.shape == (2, 16)
    assert enc.count_truncated(["short", "word " * 200]) == 1
    inputs = enc.processor(text=texts, images=imgs, return_tensors="pt", padding=True, truncation=True, max_length=77)
    with torch.no_grad():
        full = enc.model(**inputs)
    norm = lambda x: torch.nn.functional.normalize(x, dim=-1).numpy()  # noqa: E731
    assert np.allclose(t, norm(full.text_embeds), atol=1e-5)
    assert np.allclose(v, norm(full.image_embeds), atol=1e-5)


def test_clip_cli_then_evaluate(tmp_path, tiny_clip):
    from PIL import Image

    cfg_path = _setup(tmp_path, with_clip=False, n=20)
    cfg = load_config(cfg_path)
    charts = [json.loads(line) for line in (processed_dir(cfg, "synth") / "charts.jsonl").read_text().splitlines()]
    for i, c in enumerate(charts[:-1]):  # the last image is missing on purpose
        c["image_path"] = str(tmp_path / f"img{i}.png")
        Image.new("RGB", (40, 30), (i * 12, 100, 200)).save(c["image_path"])
    charts[-1]["image_path"] = str(tmp_path / "missing.png")
    write_jsonl(processed_dir(cfg, "synth") / "charts.jsonl", charts)

    out = _run("qacr.encode.clip", cfg_path, "--source", "synth", "--set", f"clip.model={tiny_clip}")
    assert "synth/clip_query: 20 vectors" in out and "synth/clip_image: 19 vectors" in out
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "zs_clip", "zs_clip_desc", "rrf_clip_desc")
    metrics = json.loads((tmp_path / "results" / "synth" / "metrics.json").read_text())
    assert {"zs_clip", "zs_clip_desc", "rrf_clip_desc"} <= set(metrics)
