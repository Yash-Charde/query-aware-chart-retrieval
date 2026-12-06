"""Train projection heads + query-aware gate on cached embeddings.

Supports mixed input dimensions.

For the CLIP-B/16 + gold-table experiment:

    Query:
        CLIP text embedding      512-D

    Semantic chart branch:
        CLIP image embedding     512-D

    Table/data branch:
        BGE gold-table embedding 768-D

Only the projection heads, gate, calibration parameters and
temperature are trained. CLIP and BGE remain frozen.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import (
    base_parser,
    load_config,
    to_plain,
)
from .data.store import (
    ChartStore,
    QuerySet,
    excluded_ids,
)
from .evaluate.metrics import (
    evaluate_rankings,
    topk_from_scores,
)
from .evaluate.scoring import model_scorer
from .io import resolve_device
from .model.losses import retrieval_loss
from .model.retriever import QueryAwareRetriever


log = logging.getLogger(__name__)


class SourceBalancedSampler:
    """Mix sources in fixed proportions within each batch."""

    def __init__(
        self,
        sources: np.ndarray,
        weights: dict,
        batch_size: int,
        rng: np.random.Generator,
    ):
        self.rng = rng
        self.batch_size = batch_size

        self.groups = {
            s: np.flatnonzero(
                sources == s
            )
            for s in np.unique(
                sources
            )
        }

        w = np.array(
            [
                float(
                    weights.get(
                        s,
                        1.0,
                    )
                )
                for s
                in self.groups
            ]
        )

        self.p = (
            w / w.sum()
        )

        self.order = {
            s:
            rng.permutation(ix)
            for s, ix
            in self.groups.items()
        }

        self.ptr = {
            s: 0
            for s
            in self.groups
        }

        self.steps_per_epoch = max(
            1,
            math.ceil(
                len(sources)
                / batch_size
            ),
        )

    def _take(
        self,
        s,
        n,
    ):
        out = []

        while n > 0:

            if (
                self.ptr[s]
                >= len(
                    self.order[s]
                )
            ):

                self.order[s] = (
                    self.rng.permutation(
                        self.groups[s]
                    )
                )

                self.ptr[s] = 0

            take = min(
                n,
                len(
                    self.order[s]
                )
                - self.ptr[s],
            )

            out.append(
                self.order[s][
                    self.ptr[s]:
                    self.ptr[s] + take
                ]
            )

            self.ptr[s] += take
            n -= take

        if out:

            return np.concatenate(
                out
            )

        return np.zeros(
            0,
            dtype=int,
        )

    def batch(
        self,
    ) -> np.ndarray:

        counts = (
            self.rng.multinomial(
                self.batch_size,
                self.p,
            )
        )

        return np.concatenate(
            [
                self._take(
                    s,
                    int(n),
                )
                for s, n
                in zip(
                    self.groups,
                    counts,
                )
                if n > 0
            ]
        )


@torch.no_grad()
def mine_hard_negatives(
    model,
    queries: QuerySet,
    store: ChartStore,
    rank_min: int,
    rank_max: int,
    device: str,
    chunk: int = 512,
) -> np.ndarray:
    """Mine high-ranking non-relevant charts."""

    model.eval()

    h_sem = torch.as_tensor(
        store.H_sem,
        device=device,
    )

    h_tab = torch.as_tensor(
        store.H_tab,
        device=device,
    )

    rel = torch.as_tensor(
        store.R,
        device=device,
    )

    z_sem, z_tab = (
        model.encode_charts(
            h_sem,
            h_tab,
        )
    )

    rank_max = min(
        rank_max,
        len(store) - 1,
    )

    out = []

    for s in range(
        0,
        len(queries),
        chunk,
    ):

        e = min(
            s + chunk,
            len(queries),
        )

        S, _, _, _ = model.score(
            torch.as_tensor(
                queries.H[s:e],
                device=device,
            ),
            z_sem,
            z_tab,
            rel,
        )

        for row, pos in enumerate(
            queries.positives[s:e]
        ):

            S[
                row,
                pos,
            ] = float(
                "-inf"
            )

        out.append(
            torch.topk(
                S,
                rank_max,
                dim=1,
            )
            .indices[
                :,
                rank_min:
            ]
            .cpu()
            .numpy()
        )

    model.train()

    return np.concatenate(
        out
    )


def build_batch(
    qidx,
    queries: QuerySet,
    hard_negs,
    per_query: int,
    rng,
):
    """Build candidate charts and multi-positive mask."""

    cand = {}

    # One positive chart per query.
    for i in qidx:

        cand.setdefault(
            int(
                rng.choice(
                    queries.positives[i]
                )
            ),
            None,
        )

    # Add hard negatives.
    if (
        hard_negs is not None
        and per_query > 0
    ):

        for i in qidx:

            for j in rng.choice(
                hard_negs[i],
                size=min(
                    per_query,
                    hard_negs.shape[1],
                ),
                replace=False,
            ):

                cand.setdefault(
                    int(j),
                    None,
                )

    cand = np.fromiter(
        cand.keys(),
        dtype=int,
    )

    col = {
        c: k
        for k, c
        in enumerate(cand)
    }

    mask = np.zeros(
        (
            len(qidx),
            len(cand),
        ),
        dtype=bool,
    )

    for r, i in enumerate(
        qidx
    ):

        for p in (
            queries.positives[i]
        ):

            if p in col:

                mask[
                    r,
                    col[p],
                ] = True

    return (
        cand,
        mask,
    )


def validate(
    model,
    queries: QuerySet,
    store: ChartStore,
    cfg,
    device,
):
    """Evaluate the current model on validation data."""

    score_fn, alpha_fn = (
        model_scorer(
            model,
            queries.H,
            store,
            device,
        )
    )

    top = topk_from_scores(
        score_fn,
        len(queries),
        cfg.eval.depth,
    )

    metrics, _ = (
        evaluate_rankings(
            top,
            queries.relevance,
            cfg.eval.ks,
            cfg.eval.ndcg_k,
        )
    )

    alphas = np.concatenate(
        [
            alpha_fn(
                s,
                min(
                    s + 512,
                    len(queries),
                ),
                top,
            )
            for s
            in range(
                0,
                len(queries),
                512,
            )
        ]
    )

    metrics[
        "alpha_mean"
    ] = float(
        alphas.mean()
    )

    for src in np.unique(
        queries.srcs
    ):

        metrics[
            f"alpha_mean/{src}"
        ] = float(
            alphas[
                queries.srcs == src
            ].mean()
        )

    model.train()

    return metrics


def main(
    argv=None,
):
    """Train the retrieval model."""

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s "
            "%(levelname)s "
            "%(message)s"
        ),
    )

    args = base_parser(
        "Train the query-aware retriever"
    ).parse_args(
        argv
    )

    cfg = load_config(
        args.config,
        args.set,
    )

    tc = cfg.train
    mc = cfg.model

    torch.manual_seed(
        tc.seed
    )

    rng = np.random.default_rng(
        tc.seed
    )

    device = resolve_device(
        tc.device
    )

    # =========================================================
    # Dataset setup
    # =========================================================

    excluded = excluded_ids(
        cfg
    )

    if not excluded:

        log.warning(
            "no excluded_charts.txt found: "
            "run `python -m qacr.data.dedup` "
            "before real training"
        )

    table_field = cfg.get(
        "table_field",
        "table",
    )

    # ---------------------------------------------------------
    # Training data
    # ---------------------------------------------------------

    train_store = ChartStore(
        cfg,
        cfg.sources.train,
        "train",
        excluded,
        table_field,
    )

    train_q = QuerySet(
        cfg,
        cfg.sources.train,
        "train",
        train_store,
    )

    # ---------------------------------------------------------
    # Validation data
    # ---------------------------------------------------------

    val_store = ChartStore(
        cfg,
        cfg.sources.train,
        "val",
        excluded,
        table_field,
    )

    val_q = QuerySet(
        cfg,
        cfg.sources.train,
        "val",
        val_store,
    )

    log.info(
        "train: %d queries / %d charts | "
        "val: %d queries / %d charts",
        len(train_q),
        len(train_store),
        len(val_q),
        len(val_store),
    )

    # =========================================================
    # Infer representation dimensions
    # =========================================================

    query_dim = (
        train_q.H.shape[1]
    )

    sem_dim = (
        train_store.H_sem.shape[1]
    )

    tab_dim = (
        train_store.H_tab.shape[1]
    )

    log.info(
        "representation dimensions: "
        "query=%d semantic=%d table=%d",
        query_dim,
        sem_dim,
        tab_dim,
    )

    # =========================================================
    # Model
    # =========================================================

    model = QueryAwareRetriever(
        query_dim=query_dim,
        sem_dim=sem_dim,
        tab_dim=tab_dim,
        proj_dim=mc.proj_dim,
        hidden=mc.hidden,
        dropout=mc.dropout,
        gate=mc.gate,
        gate_hidden=mc.gate_hidden,
        rel_dim=train_store.R.shape[1],
        calibrate=mc.calibrate,
        init_temperature=mc.init_temperature,
    ).to(
        device
    )

    # =========================================================
    # Optimizer
    # =========================================================

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=tc.lr,
        weight_decay=tc.weight_decay,
    )

    # =========================================================
    # Sampler
    # =========================================================

    sampler = SourceBalancedSampler(
        train_q.srcs,
        tc.source_weights,
        tc.batch_size,
        rng,
    )

    total = (
        sampler.steps_per_epoch
        * tc.epochs
    )

    warmup = max(
        1,
        int(
            tc.warmup_frac
            * total
        ),
    )

    sched = (
        torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s:
            min(
                1.0,
                (
                    s + 1
                )
                / warmup,
            )
            * 0.5
            * (
                1
                + math.cos(
                    math.pi
                    * min(
                        1.0,
                        s / total,
                    )
                )
            ),
        )
    )

    # =========================================================
    # Cached frozen representations
    # =========================================================

    H_q = torch.as_tensor(
        train_q.H,
        device=device,
    )

    H_sem = torch.as_tensor(
        train_store.H_sem,
        device=device,
    )

    H_tab = torch.as_tensor(
        train_store.H_tab,
        device=device,
    )

    R = torch.as_tensor(
        train_store.R,
        device=device,
    )

    # =========================================================
    # Run directory
    # =========================================================

    run_dir = (
        Path(
            cfg.paths.runs
        )
        / (
            tc.run_name
            or mc.gate
        )
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        run_dir
        / "config.json"
    ).write_text(
        json.dumps(
            to_plain(cfg),
            indent=2,
        )
    )

    log_path = (
        run_dir
        / "log.jsonl"
    )

    log_path.write_text(
        ""
    )

    # =========================================================
    # Training
    # =========================================================

    hn = tc.hard_negatives

    hard_negs = None
    best = -1.0

    model.train()

    for epoch in range(
        tc.epochs
    ):

        # -----------------------------------------------------
        # Hard-negative mining
        # -----------------------------------------------------

        if (
            hn.enabled
            and epoch
            >= hn.start_epoch
        ):

            hard_negs = (
                mine_hard_negatives(
                    model,
                    train_q,
                    train_store,
                    hn.rank_min,
                    hn.rank_max,
                    device,
                )
            )

        t0 = time.time()
        losses = []

        # -----------------------------------------------------
        # Batches
        # -----------------------------------------------------

        for _ in range(
            sampler.steps_per_epoch
        ):

            qidx = (
                sampler.batch()
            )

            cand, mask = (
                build_batch(
                    qidx,
                    train_q,
                    hard_negs,
                    hn.per_query,
                    rng,
                )
            )

            cand_t = torch.as_tensor(
                cand,
                device=device,
            )

            out = model(
                H_q[qidx],
                H_sem[cand_t],
                H_tab[cand_t],
                R[cand_t],
            )

            loss, parts = (
                retrieval_loss(
                    out,
                    torch.as_tensor(
                        mask,
                        device=device,
                    ),
                    model.temperature_scale(),
                    tc.aux_weight,
                    mc.gate,
                )
            )

            opt.zero_grad(
                set_to_none=True
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            opt.step()

            sched.step()

            losses.append(
                loss.item()
            )

        # -----------------------------------------------------
        # Validation
        # -----------------------------------------------------

        val = validate(
            model,
            val_q,
            val_store,
            cfg,
            device,
        )

        record = {
            "epoch":
                epoch,

            "train_loss":
                float(
                    np.mean(
                        losses
                    )
                ),

            "seconds":
                round(
                    time.time()
                    - t0,
                    1,
                ),

            "temperature":
                float(
                    1
                    / model.temperature_scale()
                ),

            **{
                f"val/{k}": v
                for k, v
                in val.items()
            },
        }

        with open(
            log_path,
            "a",
        ) as f:

            f.write(
                json.dumps(
                    record
                )
                + "\n"
            )

        log.info(
            "epoch %d "
            "loss %.4f "
            "val MRR %.4f "
            "R@1 %.4f "
            "alpha %.3f",
            epoch,
            record["train_loss"],
            val["mrr"],
            val["recall@1"],
            val["alpha_mean"],
        )

        # -----------------------------------------------------
        # Best checkpoint
        # -----------------------------------------------------

        if val["mrr"] > best:

            best = (
                val["mrr"]
            )

            torch.save(
                {
                    "state_dict":
                        model.state_dict(),

                    "config":
                        to_plain(cfg),

                    "epoch":
                        epoch,

                    "val":
                        val,

                    "rel_dim":
                        train_store.R.shape[1],

                    # New mixed-dimension checkpoint format.
                    "query_dim":
                        query_dim,

                    "sem_dim":
                        sem_dim,

                    "tab_dim":
                        tab_dim,

                    # Retained for compatibility with older
                    # code/checkpoints where possible.
                    "in_dim":
                        (
                            sem_dim
                            if (
                                query_dim
                                == sem_dim
                                == tab_dim
                            )
                            else None
                        ),
                },
                run_dir
                / "best.pt",
            )

    print(
        f"best val MRR "
        f"{best:.4f} -> "
        f"{run_dir / 'best.pt'}"
    )

    return run_dir


def load_model(
    path: str | Path,
    device: str = "cpu",
) -> tuple[
    QueryAwareRetriever,
    dict,
]:
    """Load old or new retrieval checkpoints."""

    ckpt = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    mc = (
        ckpt["config"]["model"]
    )

    # =========================================================
    # Backward compatibility
    #
    # Old checkpoints:
    #
    #     in_dim = 768
    #
    # New checkpoints:
    #
    #     query_dim = 512
    #     sem_dim   = 512
    #     tab_dim   = 768
    # =========================================================

    old_dim = ckpt.get(
        "in_dim"
    )

    query_dim = ckpt.get(
        "query_dim",
        old_dim,
    )

    sem_dim = ckpt.get(
        "sem_dim",
        old_dim,
    )

    tab_dim = ckpt.get(
        "tab_dim",
        old_dim,
    )

    if (
        query_dim is None
        or sem_dim is None
        or tab_dim is None
    ):

        raise ValueError(
            "checkpoint does not contain "
            "valid representation dimensions"
        )

    model = QueryAwareRetriever(
        query_dim=query_dim,
        sem_dim=sem_dim,
        tab_dim=tab_dim,
        proj_dim=mc["proj_dim"],
        hidden=mc["hidden"],
        dropout=mc["dropout"],
        gate=mc["gate"],
        gate_hidden=mc["gate_hidden"],
        rel_dim=ckpt["rel_dim"],
        calibrate=mc["calibrate"],
        init_temperature=mc[
            "init_temperature"
        ],
    ).to(
        device
    )

    model.load_state_dict(
        ckpt["state_dict"]
    )

    model.eval()

    return (
        model,
        ckpt,
    )


if __name__ == "__main__":
    main()
