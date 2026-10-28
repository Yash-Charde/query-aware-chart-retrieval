"""Query-aware two-branch retriever (Sections 3.2-3.3 of the proposal).

Inputs are frozen BGE vectors (768-d). Trainable parts:
  * projection heads: query -> z_q, description -> z_sem, table -> z_table
  * a gate that outputs alpha (weight of the semantic branch); beta = 1 - alpha
  * per-branch calibration (scale, offset) so the two cosine ranges are comparable
  * a temperature for the contrastive loss

Score: S(q, c) = alpha * (a1 * cos(z_q, z_sem) + b1) + (1 - alpha) * (a2 * cos(z_q, z_table) + b2)

Gate modes (baselines and the full model share all other code):
  sem_only          alpha = 1
  table_only        alpha = 0
  fixed             alpha = 0.5 (equal weight)
  global            one learned alpha for every query
  query_gate        alpha = MLP(query vector)                     <- main model
  reliability_gate  alpha also depends on the chart's table reliability features (RQ4)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GATES = ["sem_only", "table_only", "fixed", "global", "query_gate", "reliability_gate"]


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))
        self.skip = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.zeros_(self.net[-1].weight)  # start as a pure linear projection
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.normalize(self.net(x) + self.skip(x), dim=-1)


class QueryAwareRetriever(nn.Module):
    def __init__(self, in_dim=768, proj_dim=512, hidden=768, dropout=0.1, gate="query_gate",
                 gate_hidden=128, rel_dim=8, calibrate=True, init_temperature=0.05):
        super().__init__()
        if gate not in GATES:
            raise ValueError(f"gate must be one of {GATES}")
        self.gate_mode = gate
        self.calibrate = calibrate
        self.q_head = ProjectionHead(in_dim, hidden, proj_dim, dropout)
        self.sem_head = ProjectionHead(in_dim, hidden, proj_dim, dropout)
        self.tab_head = ProjectionHead(in_dim, hidden, proj_dim, dropout)
        # All heads start from the same orthogonal projection, so at step 0 the model
        # scores like zero-shot BGE instead of random noise. They diverge during training.
        shared = torch.empty(proj_dim, in_dim)
        nn.init.orthogonal_(shared)
        for head in (self.q_head, self.sem_head, self.tab_head):
            with torch.no_grad():
                head.skip.weight.copy_(shared)

        if gate == "global":
            self.global_logit = nn.Parameter(torch.zeros(1))
        if gate in ("query_gate", "reliability_gate"):
            self.gate_mlp = nn.Sequential(nn.Linear(in_dim, gate_hidden), nn.GELU(), nn.Linear(gate_hidden, 1))
            nn.init.zeros_(self.gate_mlp[-1].weight)  # start at alpha = 0.5
            nn.init.zeros_(self.gate_mlp[-1].bias)
        if gate == "reliability_gate":
            # logit = g(q) + w.r_c + (W q).r_c : chart-dependent, still cheap (no B x N MLP)
            self.rel_linear = nn.Linear(rel_dim, 1, bias=False)
            self.rel_query = nn.Linear(in_dim, rel_dim, bias=False)
            nn.init.zeros_(self.rel_linear.weight)
            nn.init.zeros_(self.rel_query.weight)

        self.cal_log_scale = nn.Parameter(torch.zeros(2))
        self.cal_bias = nn.Parameter(torch.zeros(2))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    # ----- encoders -----
    def encode_query(self, h_q):
        return self.q_head(h_q)

    def encode_charts(self, h_sem, h_tab):
        return self.sem_head(h_sem), self.tab_head(h_tab)

    # ----- gate -----
    @property
    def chart_dependent_gate(self) -> bool:
        return self.gate_mode == "reliability_gate"

    def alpha(self, h_q, rel=None):
        """(B, 1) for query-only gates, (B, N) for the reliability gate."""
        B = h_q.shape[0]
        if self.gate_mode == "sem_only":
            return h_q.new_ones(B, 1)
        if self.gate_mode == "table_only":
            return h_q.new_zeros(B, 1)
        if self.gate_mode == "fixed":
            return h_q.new_full((B, 1), 0.5)
        if self.gate_mode == "global":
            return torch.sigmoid(self.global_logit).expand(B, 1)
        logit = self.gate_mlp(h_q)  # (B, 1)
        if self.gate_mode == "reliability_gate":
            if rel is None:
                raise ValueError("reliability_gate needs chart reliability features")
            logit = logit + self.rel_linear(rel).T + self.rel_query(h_q) @ rel.T  # (B, N)
        return torch.sigmoid(logit)

    def scales(self):
        if not self.calibrate:
            return torch.ones(2, device=self.cal_bias.device), torch.zeros(2, device=self.cal_bias.device)
        return self.cal_log_scale.exp(), self.cal_bias

    # ----- scoring -----
    def score(self, h_q, z_sem, z_tab, rel=None):
        """Scores of queries against already-projected charts. Returns S, s_sem, s_tab, alpha."""
        z_q = self.encode_query(h_q)
        s_sem = z_q @ z_sem.T
        s_tab = z_q @ z_tab.T
        a = self.alpha(h_q, rel)
        scale, bias = self.scales()
        S = a * (scale[0] * s_sem + bias[0]) + (1 - a) * (scale[1] * s_tab + bias[1])
        return S, s_sem, s_tab, a

    def forward(self, h_q, h_sem, h_tab, rel=None):
        z_sem, z_tab = self.encode_charts(h_sem, h_tab)
        S, s_sem, s_tab, a = self.score(h_q, z_sem, z_tab, rel)
        return {"S": S, "s_sem": s_sem, "s_tab": s_tab, "alpha": a}

    # ----- single-index search (Section 7, "efficient") -----
    def chart_index_vectors(self, h_sem, h_tab):
        """[z_sem ; z_table] per chart: one FAISS index for every query-only gate."""
        z_sem, z_tab = self.encode_charts(h_sem, h_tab)
        return torch.cat([z_sem, z_tab], dim=-1)

    def query_index_vectors(self, h_q):
        """[alpha*a1*z_q ; (1-alpha)*a2*z_q]: its dot product with chart vectors equals S
        up to a per-query constant, so the ranking is exactly the same."""
        if self.chart_dependent_gate:
            raise ValueError("the reliability gate depends on the chart; use brute-force scoring")
        z_q = self.encode_query(h_q)
        a = self.alpha(h_q)
        scale, _ = self.scales()
        return torch.cat([a * scale[0] * z_q, (1 - a) * scale[1] * z_q], dim=-1)

    def temperature_scale(self):
        return self.logit_scale.clamp(max=math.log(100.0)).exp()
