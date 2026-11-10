import math

import numpy as np

from qacr.evaluate.metrics import evaluate_rankings, query_metrics
from qacr.evaluate.significance import paired_bootstrap


def test_single_relevant():
    m = query_metrics([5, 3, 9], {3: 1.0}, ks=(1, 2), ndcg_k=3)
    assert m["recall@1"] == 0 and m["recall@2"] == 1
    assert m["mrr"] == 0.5 and m["top1"] == 0
    assert math.isclose(m["ndcg@3"], 1 / math.log2(3))
    assert m["precision@2"] == 0.5


def test_multi_relevant_and_miss():
    m = query_metrics([1, 2, 3], {1: 1.0, 3: 1.0, 7: 1.0}, ks=(3,), ndcg_k=3)
    assert math.isclose(m["recall@3"], 2 / 3)
    assert m["mrr"] == 1.0
    miss = query_metrics([1, 2], {9: 1.0}, ks=(1,), ndcg_k=2)
    assert miss["mrr"] == 0 and miss["ndcg@2"] == 0


def test_evaluate_rankings_mean():
    top = np.array([[0, 1], [1, 0]])
    overall, per_q = evaluate_rankings(top, [{0: 1.0}, {0: 1.0}], ks=(1,), ndcg_k=2)
    assert overall["recall@1"] == 0.5 and len(per_q) == 2


def test_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    b = rng.random(300)
    res = paired_bootstrap(b + 0.1, b, n=2000)
    assert res["p_value"] < 0.01 and res["ci95"][0] > 0


def test_cohens_kappa():
    from qacr.evaluate.agreement import cohens_kappa

    assert cohens_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(cohens_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_set_overrides_accumulate():
    """Two --set flags must add up (job scripts add their own --set after the user's)."""
    from qacr.config import base_parser, load_config

    args = base_parser("t").parse_args(["--set", "qwen.backend=server", "--set", "qwen.max_new_tokens=99"])
    cfg = load_config("configs/default.yaml", args.set)
    assert cfg.qwen.backend == "server" and cfg.qwen.max_new_tokens == 99
