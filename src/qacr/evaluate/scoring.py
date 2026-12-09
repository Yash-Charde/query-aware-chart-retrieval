"""Score functions shared by validation and the final evaluation."""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def model_scorer(model, H_q: np.ndarray, store, device="cpu"):
    """Returns score_fn(start, end) for a trained model, plus an alpha-per-query function."""
    model.eval()
    h_sem = torch.as_tensor(store.H_sem, device=device)
    h_tab = torch.as_tensor(store.H_tab, device=device)
    rel = torch.as_tensor(store.R, device=device)
    z_sem, z_tab = model.encode_charts(h_sem, h_tab)
    hq = torch.as_tensor(H_q, device=device)

    @torch.no_grad()
    def score_fn(s, e):
        S, _, _, _ = model.score(hq[s:e], z_sem, z_tab, rel)
        return S.float().cpu()

    @torch.no_grad()
    def alpha_fn(s, e, top=None):
        a = model.alpha(hq[s:e], rel)
        if a.shape[1] == 1:
            return a[:, 0].cpu().numpy()
        # chart-dependent gate: report alpha for each query's top-ranked chart
        idx = torch.as_tensor(top[s:e, 0], device=device)
        return a.gather(1, idx[:, None])[:, 0].cpu().numpy()

    return score_fn, alpha_fn


def cosine_scorer(H_q: np.ndarray, H_c: np.ndarray):
    """Zero-shot: raw BGE cosine (vectors are already normalized)."""
    def score_fn(s, e):
        return torch.as_tensor(H_q[s:e] @ H_c.T)
    return score_fn


def mixed_cosine_scorer(H_q, H_a, H_b, w=0.5):
    def score_fn(s, e):
        return torch.as_tensor(w * (H_q[s:e] @ H_a.T) + (1 - w) * (H_q[s:e] @ H_b.T))
    return score_fn


def rrf_from_tops(tops: list[np.ndarray], n_charts: int, k: int = 60):
    """Reciprocal rank fusion of several top-depth rankings (Cormack et al., 2009)."""
    def score_fn(s, e):
        out = np.zeros((e - s, n_charts), dtype=np.float32)
        for top in tops:
            for row, ranking in enumerate(top[s:e]):
                out[row, ranking] += 1.0 / (k + np.arange(1, len(ranking) + 1))
        return torch.as_tensor(out)
    return score_fn


def zscore_fusion(score_fns, weights):
    """Weighted sum of several methods' scores after z-scoring each query's row.

    Different encoders score on different scales (CLIP cosines sit around 0.2-0.3, BGE
    around 0.6-0.8), so each row is standardized before mixing. No tuning on the test set.
    """
    def score_fn(s, e):
        out = None
        for fn, w in zip(score_fns, weights):
            S = torch.as_tensor(fn(s, e)).float()
            S = (S - S.mean(dim=1, keepdim=True)) / (S.std(dim=1, keepdim=True) + 1e-6)
            out = w * S if out is None else out + w * S
        return out
    return score_fn
