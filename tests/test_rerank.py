"""View fusion (fuse_*) and cross-encoder reranking (rerank_*) in the evaluation."""
import json

import numpy as np
import pytest

from qacr.config import load_config
from qacr.evaluate.rerank import pair_score_fn, rerank
from qacr.io import save_embeddings
from test_clip import D, _setup, _unit
from test_end_to_end import _run


class OracleScorer:
    """Stands in for a cross-encoder: gives the right chart a high score (query i <-> chart i)."""

    def score(self, queries, docs, show_progress=True):
        return np.array([10.0 if q.split()[-1] == d.split()[-1] else 0.0 for q, d in zip(queries, docs)])


def test_rerank_reorders_only_top_k():
    n = 30
    queries = [f"query {i}" for i in range(n)]
    docs = [f"chart {i}" for i in range(n)]
    rng = np.random.default_rng(0)
    base = np.array([rng.permutation(n) for _ in range(n)])
    cands = [[i, (i + 1) % n, (i + 2) % n] for i in range(n)]
    top, pair_scores = rerank(OracleScorer(), queries, docs, base, k=10, candidates=cands)
    for i in range(n):
        assert sorted(top[i][:10]) == sorted(base[i][:10])          # same candidates, new order
        assert list(top[i][10:]) == list(base[i][10:])               # tail untouched
        in_head = i in base[i][:10]
        assert (top[i][0] == i) == in_head                           # right chart first iff it was in the top 10
        assert set(cands[i]) <= set(pair_scores[i])                  # group candidates scored too
    S = pair_score_fn(pair_scores, n)(0, 2)
    assert S.shape == (2, n) and S[0, 0] == 10.0                  # query 0's own chart is in its group
    unscored = [c for c in range(n) if c not in pair_scores[0]]
    assert unscored and all(S[0, c] == -1e9 for c in unscored)


def test_fuse_method_runs(tmp_path):
    cfg_path = _setup(tmp_path, with_clip=False)
    cfg = load_config(cfg_path)
    # a second informative view with independent noise (stands in for the title/axis vectors)
    from qacr.io import load_embeddings
    ids, desc = load_embeddings(cfg, "synth", "desc")
    rng = np.random.default_rng(1)
    meta = _unit(desc + 0.6 * rng.normal(size=desc.shape) / np.sqrt(D))
    save_embeddings(cfg, "synth", "meta", ids, meta)
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "zs_meta", "fuse_desc_meta")
    metrics = json.loads((tmp_path / "results" / "synth" / "metrics.json").read_text())
    mrr = {m: e["overall"]["mrr"] for m, e in metrics.items()}
    assert set(mrr) == {"zs_desc", "zs_meta", "fuse_desc_meta"}
    assert mrr["fuse_desc_meta"] >= min(mrr["zs_desc"], mrr["zs_meta"])


@pytest.fixture(scope="module")
def tiny_reranker(tmp_path_factory):
    """A randomly initialized, very small BERT cross-encoder saved locally (no download needed)."""
    transformers = pytest.importorskip("transformers")
    out = tmp_path_factory.mktemp("tiny_reranker")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "query", "chart", "title"] + [str(i) for i in range(300)]
    (out / "vocab.txt").write_text("\n".join(words) + "\n")
    transformers.BertTokenizer(vocab_file=str(out / "vocab.txt")).save_pretrained(out)
    cfg = transformers.BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                  intermediate_size=37, max_position_embeddings=128, num_labels=1)
    transformers.BertForSequenceClassification(cfg).save_pretrained(out)
    return str(out)


def test_rerank_method_end_to_end(tmp_path, tiny_reranker):
    cfg_path = _setup(tmp_path, with_clip=False, n=40)
    _run("qacr.evaluate.run", cfg_path, "--methods", "zs_desc", "rerank_zs_desc",
         "--set", f"rerank.model={tiny_reranker}", "rerank.top_k=10", "rerank.max_length=64")
    res = tmp_path / "results" / "synth"
    metrics = json.loads((res / "metrics.json").read_text())
    assert {"zs_desc", "rerank_zs_desc"} <= set(metrics)
    assert metrics["rerank_zs_desc"]["group"]["n"] == 40
    base = [json.loads(line) for line in (res / "per_query" / "zs_desc.jsonl").read_text().splitlines()]
    rr = [json.loads(line) for line in (res / "per_query" / "rerank_zs_desc.jsonl").read_text().splitlines()]
    for b, r in zip(base, rr):
        assert sorted(b["top10"]) == sorted(r["top10"])              # top-10 reordered, not replaced
