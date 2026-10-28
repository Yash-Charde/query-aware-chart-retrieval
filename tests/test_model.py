import numpy as np
import pytest
import torch

from qacr.index import build_faiss
from qacr.model.losses import multi_positive_infonce
from qacr.model.retriever import GATES, QueryAwareRetriever


def _inputs(B=6, N=20, d=32, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = lambda *s: torch.nn.functional.normalize(torch.randn(*s, generator=g), dim=-1)
    return f(B, d), f(N, d), f(N, d), torch.rand(N, k, generator=g)


@pytest.mark.parametrize("gate", GATES)
def test_alpha_shapes_and_range(gate):
    hq, hs, ht, r = _inputs()
    m = QueryAwareRetriever(in_dim=32, proj_dim=16, hidden=32, gate=gate)
    out = m(hq, hs, ht, r)
    assert out["S"].shape == (6, 20)
    a = out["alpha"]
    assert a.shape == ((6, 20) if gate == "reliability_gate" else (6, 1))
    assert torch.all((a >= 0) & (a <= 1))
    if gate == "sem_only":
        assert torch.all(a == 1)
    if gate == "table_only":
        assert torch.all(a == 0)


@pytest.mark.parametrize("gate", ["fixed", "global", "query_gate"])
def test_single_index_matches_brute_force(gate):
    """The concatenated FAISS vectors must give exactly the model's ranking."""
    hq, hs, ht, _ = _inputs(B=5, N=40)
    m = QueryAwareRetriever(in_dim=32, proj_dim=16, hidden=32, gate=gate).eval()
    with torch.no_grad():
        for p in m.parameters():  # move away from the symmetric initialisation
            p.add_(0.3 * torch.randn_like(p))
        S = m(hq, hs, ht)["S"].numpy()
        index = build_faiss(m.chart_index_vectors(hs, ht).numpy())
        _, rows = index.search(m.query_index_vectors(hq).numpy().astype(np.float32), 40)
    assert (rows == np.argsort(-S, axis=1)).all()


def test_reliability_gate_refuses_single_index():
    m = QueryAwareRetriever(in_dim=32, proj_dim=16, hidden=32, gate="reliability_gate")
    with pytest.raises(ValueError):
        m.query_index_vectors(torch.randn(2, 32))


def test_infonce_multi_positive():
    logits = torch.tensor([[5.0, 5.0, 0.0]])
    one = multi_positive_infonce(logits, torch.tensor([[True, False, False]]))
    both = multi_positive_infonce(logits, torch.tensor([[True, True, False]]))
    assert both < one  # a second relevant chart is not punished as a negative
    with pytest.raises(ValueError):
        multi_positive_infonce(logits, torch.tensor([[False, False, False]]))
