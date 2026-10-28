"""Contrastive losses."""
from __future__ import annotations

import torch


def multi_positive_infonce(logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
    """InfoNCE where a query may have several positive candidates.

    logits: (B, M) scaled scores of each query against M candidate charts.
    pos_mask: (B, M) bool, True where the candidate is relevant. Every row needs one.
    Other relevant charts are never treated as negatives.
    loss = -log( sum_pos exp(logit) / sum_all exp(logit) )
    """
    if not bool(pos_mask.any(dim=1).all()):
        raise ValueError("every query needs at least one positive in the batch")
    lse_all = torch.logsumexp(logits, dim=1)
    lse_pos = torch.logsumexp(logits.masked_fill(~pos_mask, float("-inf")), dim=1)
    return (lse_all - lse_pos).mean()


def retrieval_loss(out: dict, pos_mask: torch.Tensor, scale: torch.Tensor, aux_weight: float, gate_mode: str):
    """Fused loss plus per-branch losses, so neither head is starved when the gate leans one way."""
    loss = multi_positive_infonce(scale * out["S"], pos_mask)
    parts = {"fused": loss.item()}
    if aux_weight > 0:
        branches = {"sem": out["s_sem"], "tab": out["s_tab"]}
        if gate_mode == "sem_only":
            branches.pop("tab")
        if gate_mode == "table_only":
            branches.pop("sem")
        for name, s in branches.items():
            aux = multi_positive_infonce(scale * s, pos_mask)
            loss = loss + aux_weight * aux
            parts[name] = aux.item()
    return loss, parts
