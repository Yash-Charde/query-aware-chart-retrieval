import json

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


def test_crbench_adapter(tmp_path):
    _img(tmp_path / "images" / "a.png")
    _img(tmp_path / "images" / "b.png")
    (tmp_path / "queries.json").write_text(json.dumps(
        [{"id": "q1", "question": "chart about sales", "target": "a.png", "type": "precise"},
         {"id": "q2", "question": "chart about costs", "target": ["b", "a"], "type": "fuzzy"}]))
    cc = {"queries_file": "queries.json", "charts_dir": "images", "query_id_field": "id",
          "query_text_field": "question", "positives_field": "target", "query_kind_field": "type"}
    charts, queries = crbench.prepare(tmp_path, cc)
    assert len(charts) == 2
    assert queries[0]["positives"] == ["crbench/a"] and queries[0]["kind"] == "precise"
    assert queries[1]["positives"] == ["crbench/a", "crbench/b"]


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
