import json
from pathlib import Path

import numpy as np
from PIL import Image

from qacr.data import chart2text, chartqa, crbench
from qacr.data.dedup import near_duplicate_mask, phash_int


def _img(path, color=(200, 30, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), "white")
    for x in range(10, 30):
        for y in range(10, 40):
            img.putpixel((x, y), color)
    img.save(path)


def test_chartqa(tmp_path):
    root = tmp_path / "ChartQA Dataset"
    for split in ("train", "val", "test"):
        (root / split / "tables").mkdir(parents=True)
        _img(root / split / "png" / "two_col_1.png")
        (root / split / "tables" / "two_col_1.csv").write_text("Year,Value\n2020,1\n2021,2\n")
        rows = [{"imgname": "two_col_1.png", "query": "What was the value in 2021?", "label": "2"},
                {"imgname": "two_col_1.png", "query": "When was it lowest?", "label": "2020"}]
        (root / split / f"{split}_augmented.json").write_text(json.dumps(rows))
    charts, queries = chartqa.prepare(root)
    assert len(charts) == 3 and len(queries) == 6
    assert charts[0]["gold_table"].startswith("Year | Value")
    assert queries[0]["positives"] == [charts[0]["chart_id"]]


def test_chart2text(tmp_path):
    root = tmp_path / "statista_dataset" / "dataset"
    for base, n in ((root, "5"), (root / "multiColumn", "7")):
        _img(base / "imgs" / f"{n}.png")
        (base / "captions").mkdir(parents=True, exist_ok=True)
        (base / "titles").mkdir(parents=True, exist_ok=True)
        (base / "data").mkdir(parents=True, exist_ok=True)
        (base / "captions" / f"{n}.txt").write_text("Sales grew strongly , reaching 5 million in 2020 . More text .")
        (base / "titles" / f"{n}.txt").write_text(f"Sales chart {n}")
        (base / "data" / f"{n}.csv").write_text("Year,Sales\n2019,4\n2020,5\n")
        (base / "metadata.csv").write_text(f"id,title,xAxis,yAxis,chartType\n{n},Sales chart {n},Year,Sales,bar\n")
    (root / "dataset_split").mkdir()
    (root / "dataset_split" / "train_index_mapping.csv").write_text("File_No\ntwo_col-5.txt\nmulti_col-7.txt\n")
    charts, queries = chart2text.prepare(root, "c2t_statista")
    assert {c["chart_id"] for c in charts} == {"c2t_statista/two_col-5", "c2t_statista/multi_col-7"}
    assert queries[0]["text"] == "Sales grew strongly, reaching 5 million in 2020."
    assert charts[0]["metadata"]["y_axis"] == "Sales" and charts[0]["gold_table"].startswith("Year | Sales")
    _, by_title = chart2text.prepare(root, "c2t_statista", query_field="title")
    assert by_title[1]["text"] == "Sales chart 7"


def _png_bytes(seed, size=(96, 64)):
    """A distinct random bar chart per seed (perceptual hashes differ clearly)."""
    import io
    import random
    rnd = random.Random(seed)
    img = Image.new("RGB", size, "white")
    for b in range(6):
        h = rnd.randint(5, size[1] - 5)
        for x in range(4 + b * 15, 14 + b * 15):
            for y in range(size[1] - h, size[1]):
                img.putpixel((x, y), (40, 90, 160))
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def test_crbench_real_layout(tmp_path):
    """Mirrors the Hugging Face release: arrow corpus, precise/fuzzy json, images_sorted groups."""
    import pyarrow as pa

    names = ["pew_a.png", "pew_b.png", "pew_c.png", "pew_d.png", "pew_e.png", "pew_a.png"]  # one duplicate name
    images = [_png_bytes(seed) for seed in range(6)]
    schema = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])), ("file_name", pa.string())])
    for k, rows in enumerate([range(0, 3), range(3, 6)]):
        batch = pa.record_batch([pa.array([{"bytes": images[r], "path": None} for r in rows], schema.field("image").type),
                                 pa.array([names[r] for r in rows])], schema=schema)
        with pa.OSFile(str(tmp_path / f"data-0000{k}-of-00002.arrow"), "wb") as sink:
            with pa.ipc.new_stream(sink, schema) as writer:
                writer.write_batch(batch)

    group = tmp_path / "images_sorted" / "2"
    group.mkdir(parents=True)
    for k, idx in enumerate([1, 0, 2, 3], start=1):  # target (pew_b) is 1.png
        (group / f"{k}.png").write_bytes(images[idx])
    # 5.png: same picture as pew_e but re-encoded, so only the perceptual hash matches
    from PIL import Image as PILImage
    import io
    PILImage.open(io.BytesIO(images[4])).save(group / "5.png", optimize=True)
    assert (group / "5.png").read_bytes() != images[4]

    entry = {"target_image": {"path": "/x/images_all_sorted/2/1.png", "filename": "1.png"},
             "all_images": ["1.png", "2.png", "3.png", "4.png", "5.png"],
             "origin_path": "/x/allcharts/pew_b.png"}
    (tmp_path / "precise.json").write_text(json.dumps({
        "2": dict(entry, content_based_query="share of adults in 2014"),
        "9": dict(entry, content_based_query="not in corpus", origin_path="/x/allcharts/missing.png")}))
    (tmp_path / "fuzzy.json").write_text(json.dumps({"2": dict(entry, purpose_based_query="views over time")}))

    charts, queries = crbench.prepare(tmp_path, {"corpus_dir": "corpus"})
    ids = {c["chart_id"] for c in charts}
    assert ids == {"crbench/pew_a", "crbench/pew_b", "crbench/pew_c", "crbench/pew_d", "crbench/pew_e", "crbench/pew_a__dup2"}
    assert all(Path(c["image_path"]).exists() for c in charts)
    assert {q["kind"] for q in queries} == {"precise", "fuzzy"} and len(queries) == 2  # the missing one is dropped
    q = next(q for q in queries if q["kind"] == "precise")
    assert q["text"] == "share of adults in 2014" and q["positives"] == ["crbench/pew_b"]
    assert q["extra"]["candidates"] == ["crbench/pew_a", "crbench/pew_b", "crbench/pew_c", "crbench/pew_d", "crbench/pew_e"]
    charts2, _ = crbench.prepare(tmp_path, {"corpus_dir": "corpus"})  # second run reuses the extracted files
    assert len(charts2) == 6


def test_crbench_ambiguous_hash_is_not_matched(tmp_path):
    """Two corpus charts that look the same: a re-encoded group image must stay unmatched."""
    import numpy as np
    from qacr.data.crbench import match_groups

    img = _png_bytes(1)
    (tmp_path / "corpus").mkdir()
    for n in ("x", "y"):
        (tmp_path / "corpus" / f"{n}.png").write_bytes(img + b"" if n == "x" else _reencode(img))
    group = tmp_path / "images_sorted" / "7"
    group.mkdir(parents=True)
    group.joinpath("1.png").write_bytes(_reencode(img, optimize=True))
    corpus = {f"crbench/{n}": tmp_path / "corpus" / f"{n}.png" for n in ("x", "y")}
    assert match_groups(tmp_path, corpus) == {"7": {"1.png": None}}


def _reencode(data, **kw):
    import io
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, format="PNG", **kw)
    return out.getvalue()


def test_group_eval_breaks_ties_against_target():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from qacr.evaluate.run import group_eval

    qs = SimpleNamespace(candidates=[[0, 1, 2, 3, 4], [0, 1, 2, 3, 4], None], relevance=[{0: 1.0}, {0: 1.0}, {0: 1.0}])
    qs.__len__ = lambda self=qs: 3
    scores = torch.tensor([[1.0, 1.0, 1.0, 1.0, 1.0],     # all tied -> target must not win
                           [0.9, 0.1, 0.2, 0.3, 0.4],     # target clearly best
                           [0.0, 0.0, 0.0, 0.0, 0.0]])

    class Q(SimpleNamespace):
        def __len__(self):
            return 3
    res = group_eval(lambda s, e: scores[s:e], Q(**vars(qs)))
    assert res[0]["top1"] == 0.0 and res[0]["mrr"] == 0.2
    assert res[1]["top1"] == 1.0
    assert res[2] is None


def test_group_eval_mixed_group_sizes():
    """Real CRBench groups can have 4-6 distinct charts; averaging must not break."""
    import torch
    from types import SimpleNamespace
    from qacr.evaluate.metrics import mean_metrics
    from qacr.evaluate.run import group_eval

    class Q(SimpleNamespace):
        def __len__(self):
            return 2
    qs = Q(candidates=[[0, 1, 2, 3, 4], [0, 1, 2, 3]], relevance=[{0: 1.0}, {1: 1.0}])
    scores = torch.tensor([[0.9, 0.1, 0.2, 0.3, 0.4], [0.9, 0.1, 0.2, 0.3, 0.0]])
    res = group_eval(lambda s, e: scores[s:e], qs)
    assert [r["group_size"] for r in res] == [5, 4]
    avg = mean_metrics(res)
    assert avg["top1"] == 0.5 and "ndcg" in avg and 0 < avg["ndcg"] < 1


def test_dedup(tmp_path):
    _img(tmp_path / "a.png")
    _img(tmp_path / "a_copy.png")
    img = Image.new("RGB", (64, 48), "white")
    for x in range(64):
        img.putpixel((x, x % 48), (0, 0, 0))
    img.save(tmp_path / "diff.png")
    h = {n: phash_int(str(tmp_path / f"{n}.png")) for n in ("a", "a_copy", "diff")}
    train = np.array([h["a_copy"], h["diff"]], dtype=np.uint64)
    test = np.array([h["a"]], dtype=np.uint64)
    assert near_duplicate_mask(train, test, max_dist=4).tolist() == [True, False]
