"""Query-aware two-branch retriever.

Supports both the original single-input-dimension API and the
new mixed-dimension CLIP + table architecture.

Original architecture:
    query       -> BGE -> 768-D
    description -> BGE -> 768-D
    table       -> BGE -> 768-D

New CLIP architecture:
    query       -> CLIP text  -> 512-D
    chart       -> CLIP image -> 512-D
    gold table  -> BGE        -> 768-D

All representations are projected into a common retrieval space.

Score:

    S(q, c) =
        alpha * (a1 * cos(z_q, z_sem) + b1)
        +
        (1 - alpha) * (a2 * cos(z_q, z_table) + b2)

Gate modes:

    sem_only
    table_only
    fixed
    global
    query_gate
    reliability_gate
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


GATES = [
    "sem_only",
    "table_only",
    "fixed",
    "global",
    "query_gate",
    "reliability_gate",
]


class ProjectionHead(nn.Module):
    """Residual projection head followed by L2 normalization."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        dropout: float,
    ):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                in_dim,
                hidden,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
            nn.Linear(
                hidden,
                out_dim,
            ),
        )

        self.skip = nn.Linear(
            in_dim,
            out_dim,
            bias=False,
        )

        # Start nonlinear residual branch at zero.
        nn.init.zeros_(
            self.net[-1].weight
        )

        nn.init.zeros_(
            self.net[-1].bias
        )

        # Independent orthogonal projection.
        nn.init.orthogonal_(
            self.skip.weight
        )

    def forward(
        self,
        x,
    ):
        return F.normalize(
            self.net(x)
            + self.skip(x),
            dim=-1,
        )


class QueryAwareRetriever(nn.Module):
    """Query-aware two-branch retrieval model.

    Backward-compatible usage:

        QueryAwareRetriever(
            in_dim=768,
        )

    means:

        query_dim = 768
        sem_dim   = 768
        tab_dim   = 768

    New CLIP usage:

        QueryAwareRetriever(
            query_dim=512,
            sem_dim=512,
            tab_dim=768,
        )
    """

    def __init__(
        self,
        in_dim=None,
        query_dim=None,
        sem_dim=None,
        tab_dim=None,
        proj_dim=512,
        hidden=768,
        dropout=0.1,
        gate="query_gate",
        gate_hidden=128,
        rel_dim=8,
        calibrate=True,
        init_temperature=0.05,
    ):
        super().__init__()

        if gate not in GATES:
            raise ValueError(
                f"gate must be one of {GATES}"
            )

        # =====================================================
        # Backward compatibility
        # =====================================================
        #
        # Existing tests/code may call:
        #
        # QueryAwareRetriever(in_dim=768)
        #
        # The new CLIP model instead uses:
        #
        # query_dim=512
        # sem_dim=512
        # tab_dim=768
        # =====================================================

        if in_dim is not None:

            if query_dim is None:
                query_dim = in_dim

            if sem_dim is None:
                sem_dim = in_dim

            if tab_dim is None:
                tab_dim = in_dim

        # Preserve original defaults when neither API
        # explicitly supplies dimensions.

        if query_dim is None:
            query_dim = 768

        if sem_dim is None:
            sem_dim = 768

        if tab_dim is None:
            tab_dim = 768

        # =====================================================
        # Store configuration
        # =====================================================

        self.gate_mode = gate
        self.calibrate = calibrate

        self.query_dim = query_dim
        self.sem_dim = sem_dim
        self.tab_dim = tab_dim
        self.proj_dim = proj_dim

        # =====================================================
        # Projection heads
        # =====================================================

        self.q_head = ProjectionHead(
            query_dim,
            hidden,
            proj_dim,
            dropout,
        )

        self.sem_head = ProjectionHead(
            sem_dim,
            hidden,
            proj_dim,
            dropout,
        )

        self.tab_head = ProjectionHead(
            tab_dim,
            hidden,
            proj_dim,
            dropout,
        )

        # =====================================================
        # Preserve original shared initialization when all
        # three dimensions are identical.
        #
        # This keeps old behavior/tests as close as possible
        # to the original implementation.
        #
        # Mixed-dimensional CLIP mode cannot share one matrix.
        # =====================================================

        if (
            query_dim == sem_dim
            and sem_dim == tab_dim
        ):

            shared = torch.empty(
                proj_dim,
                query_dim,
            )

            nn.init.orthogonal_(
                shared
            )

            for head in (
                self.q_head,
                self.sem_head,
                self.tab_head,
            ):

                with torch.no_grad():

                    head.skip.weight.copy_(
                        shared
                    )

        # =====================================================
        # Gate
        # =====================================================

        if gate == "global":

            self.global_logit = nn.Parameter(
                torch.zeros(1)
            )

        if gate in (
            "query_gate",
            "reliability_gate",
        ):

            self.gate_mlp = nn.Sequential(
                nn.Linear(
                    query_dim,
                    gate_hidden,
                ),
                nn.GELU(),
                nn.Linear(
                    gate_hidden,
                    1,
                ),
            )

            # Start at alpha = 0.5.
            nn.init.zeros_(
                self.gate_mlp[-1].weight
            )

            nn.init.zeros_(
                self.gate_mlp[-1].bias
            )

        # =====================================================
        # Reliability gate
        # =====================================================

        if gate == "reliability_gate":

            self.rel_linear = nn.Linear(
                rel_dim,
                1,
                bias=False,
            )

            self.rel_query = nn.Linear(
                query_dim,
                rel_dim,
                bias=False,
            )

            nn.init.zeros_(
                self.rel_linear.weight
            )

            nn.init.zeros_(
                self.rel_query.weight
            )

        # =====================================================
        # Branch calibration
        # =====================================================

        self.cal_log_scale = nn.Parameter(
            torch.zeros(2)
        )

        self.cal_bias = nn.Parameter(
            torch.zeros(2)
        )

        # =====================================================
        # Contrastive temperature
        # =====================================================

        self.logit_scale = nn.Parameter(
            torch.tensor(
                math.log(
                    1.0
                    / init_temperature
                )
            )
        )

    # =========================================================
    # Encoders
    # =========================================================

    def encode_query(
        self,
        h_q,
    ):
        """Project query representation."""

        return self.q_head(
            h_q
        )

    def encode_charts(
        self,
        h_sem,
        h_tab,
    ):
        """Project semantic and table chart representations."""

        z_sem = self.sem_head(
            h_sem
        )

        z_tab = self.tab_head(
            h_tab
        )

        return (
            z_sem,
            z_tab,
        )

    # =========================================================
    # Gate
    # =========================================================

    @property
    def chart_dependent_gate(
        self,
    ) -> bool:
        """Whether alpha depends on the candidate chart."""

        return (
            self.gate_mode
            == "reliability_gate"
        )

    def alpha(
        self,
        h_q,
        rel=None,
    ):
        """Compute semantic-branch weight.

        Query-only gates:
            output shape = (B, 1)

        Reliability gate:
            output shape = (B, N)
        """

        B = h_q.shape[0]

        # -----------------------------------------------------
        # Semantic only
        # -----------------------------------------------------

        if self.gate_mode == "sem_only":

            return h_q.new_ones(
                B,
                1,
            )

        # -----------------------------------------------------
        # Table only
        # -----------------------------------------------------

        if self.gate_mode == "table_only":

            return h_q.new_zeros(
                B,
                1,
            )

        # -----------------------------------------------------
        # Fixed 50/50
        # -----------------------------------------------------

        if self.gate_mode == "fixed":

            return h_q.new_full(
                (
                    B,
                    1,
                ),
                0.5,
            )

        # -----------------------------------------------------
        # One global learned alpha
        # -----------------------------------------------------

        if self.gate_mode == "global":

            return torch.sigmoid(
                self.global_logit
            ).expand(
                B,
                1,
            )

        # -----------------------------------------------------
        # Query-dependent gate
        # -----------------------------------------------------

        logit = self.gate_mlp(
            h_q
        )

        # -----------------------------------------------------
        # Reliability-dependent gate
        # -----------------------------------------------------

        if (
            self.gate_mode
            == "reliability_gate"
        ):

            if rel is None:

                raise ValueError(
                    "reliability_gate needs "
                    "chart reliability features"
                )

            # logit =
            #
            # g(q)
            # +
            # w . r_c
            # +
            # (Wq) . r_c

            logit = (
                logit
                + self.rel_linear(
                    rel
                ).T
                + self.rel_query(
                    h_q
                )
                @ rel.T
            )

        return torch.sigmoid(
            logit
        )

    # =========================================================
    # Calibration
    # =========================================================

    def scales(
        self,
    ):
        """Return branch scales and biases."""

        if not self.calibrate:

            return (
                torch.ones(
                    2,
                    device=self.cal_bias.device,
                ),
                torch.zeros(
                    2,
                    device=self.cal_bias.device,
                ),
            )

        return (
            self.cal_log_scale.exp(),
            self.cal_bias,
        )

    # =========================================================
    # Scoring
    # =========================================================

    def score(
        self,
        h_q,
        z_sem,
        z_tab,
        rel=None,
    ):
        """Score queries against already-projected charts."""

        # -----------------------------------------------------
        # Query projection
        # -----------------------------------------------------

        z_q = self.encode_query(
            h_q
        )

        # -----------------------------------------------------
        # Semantic cosine similarity
        #
        # z_q and z_sem are normalized.
        # -----------------------------------------------------

        s_sem = (
            z_q
            @ z_sem.T
        )

        # -----------------------------------------------------
        # Table cosine similarity
        # -----------------------------------------------------

        s_tab = (
            z_q
            @ z_tab.T
        )

        # -----------------------------------------------------
        # Gate
        # -----------------------------------------------------

        a = self.alpha(
            h_q,
            rel,
        )

        # -----------------------------------------------------
        # Calibration
        # -----------------------------------------------------

        scale, bias = (
            self.scales()
        )

        semantic_score = (
            scale[0]
            * s_sem
            + bias[0]
        )

        table_score = (
            scale[1]
            * s_tab
            + bias[1]
        )

        # -----------------------------------------------------
        # Final score
        # -----------------------------------------------------

        S = (
            a
            * semantic_score
            + (
                1 - a
            )
            * table_score
        )

        return (
            S,
            s_sem,
            s_tab,
            a,
        )

    # =========================================================
    # Forward
    # =========================================================

    def forward(
        self,
        h_q,
        h_sem,
        h_tab,
        rel=None,
    ):
        """Full forward pass."""

        z_sem, z_tab = (
            self.encode_charts(
                h_sem,
                h_tab,
            )
        )

        (
            S,
            s_sem,
            s_tab,
            a,
        ) = self.score(
            h_q,
            z_sem,
            z_tab,
            rel,
        )

        return {
            "S": S,
            "s_sem": s_sem,
            "s_tab": s_tab,
            "alpha": a,
        }

    # =========================================================
    # Single-index search
    # =========================================================

    def chart_index_vectors(
        self,
        h_sem,
        h_tab,
    ):
        """Create one concatenated chart representation.

        [z_sem ; z_table]
        """

        z_sem, z_tab = (
            self.encode_charts(
                h_sem,
                h_tab,
            )
        )

        return torch.cat(
            [
                z_sem,
                z_tab,
            ],
            dim=-1,
        )

    def query_index_vectors(
        self,
        h_q,
    ):
        """Create equivalent concatenated query vector.

        Its dot product with chart_index_vectors gives the same
        ranking for query-only gates, up to a query-specific
        additive constant.
        """

        if self.chart_dependent_gate:

            raise ValueError(
                "the reliability gate depends "
                "on the chart; use brute-force scoring"
            )

        z_q = self.encode_query(
            h_q
        )

        a = self.alpha(
            h_q
        )

        scale, _ = (
            self.scales()
        )

        return torch.cat(
            [
                a
                * scale[0]
                * z_q,

                (
                    1 - a
                )
                * scale[1]
                * z_q,
            ],
            dim=-1,
        )

    # =========================================================
    # Temperature
    # =========================================================

    def temperature_scale(
        self,
    ):
        """Return learned contrastive temperature scale."""

        return (
            self.logit_scale
            .clamp(
                max=math.log(
                    100.0
                )
            )
            .exp()
        )
