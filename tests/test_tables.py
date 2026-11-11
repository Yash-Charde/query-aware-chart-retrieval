import numpy as np

from qacr.data.text import clean_text, csv_text_to_table, first_sentence, looks_like_query
from qacr.preprocess.reliability import FEATURE_NAMES, reliability_features
from qacr.preprocess.tables import normalize_deplot, number_f1, table_for_encoding

DEPLOT = "TITLE | Revenue <0x0A> Year | Revenue <0x0A> 2020 | 38 <0x0A> 2021 | 47 <0x0A> 2022 | 63"


def test_normalize_and_encode():
    t = normalize_deplot(DEPLOT)
    assert t.splitlines()[0] == "TITLE | Revenue"
    assert "2021 | 47" in t
    enc = table_for_encoding(t, max_rows=2)
    assert enc.splitlines()[0] == "Title: Revenue"
    assert enc.splitlines()[-1] == "2021 | 47"  # header + 2 rows kept
    assert "Title" not in table_for_encoding(t, keep_title=False)


def test_number_f1():
    gold = "Year | Revenue\n2020 | 38\n2021 | 47\n2022 | 63"
    assert number_f1(gold, gold)["f1"] == 1.0
    wrong = "Year | Revenue\n2020 | 38\n2021 | 90\n2022 | 63"
    assert abs(number_f1(wrong, gold)["f1"] - 2 / 3) < 1e-9
    assert number_f1("", gold)["f1"] == 0.0


def test_reliability_features():
    good = reliability_features(normalize_deplot(DEPLOT), "Revenue rose from 38 to 63.")
    bad = reliability_features("")
    assert good.shape == bad.shape == (len(FEATURE_NAMES),)
    assert bad[0] == 1.0 and good[0] == 0.0
    assert good[FEATURE_NAMES.index("desc_agreement")] == 1.0
    assert np.all((good >= 0) & (good <= 1))


def test_text_helpers():
    raw = "How many users does Facebook have ? With over 2.7 billion users , it leads ."
    assert clean_text(raw).startswith("How many users does Facebook have?")
    assert first_sentence(raw) == "How many users does Facebook have?"
    assert first_sentence("Short. Then a much longer second sentence here.").startswith("Short. Then")
    assert csv_text_to_table('Country,"Share, 2023"\nNigeria,43.5') == "Country | Share, 2023\nNigeria | 43.5"


def test_query_filter():
    assert looks_like_query("Number of venture capital funds in Germany as of 2016")
    assert not looks_like_query("United States 55 80 Spain 78 German 86 Spanish 69")
    assert not looks_like_query("Hispanic")


def test_cache_reads_only_shard_files(tmp_path):
    """Files that merely start with the step name (deplot_quality.jsonl) must be ignored."""
    from qacr.config import load_config
    from qacr.io import done_ids, load_text_cache, write_jsonl

    cfg = load_config("configs/default.yaml", [f"paths.cache={tmp_path}"])
    write_jsonl(tmp_path / "src" / "deplot.shard0.jsonl", [{"chart_id": "a", "table": "x | 1"},
                                                           {"chart_id": "b", "error": "image: broken"}])
    write_jsonl(tmp_path / "src" / "deplot.shard1.jsonl", [{"chart_id": "c", "table": "y | 2"}])
    write_jsonl(tmp_path / "src" / "deplot_quality.jsonl", [{"chart_id": "z", "f1": 0.9}])
    assert load_text_cache(cfg, "src", "deplot", "table") == {"a": "x | 1", "c": "y | 2"}
    assert done_ids(cfg, "src", "deplot") == {"a", "c"}
