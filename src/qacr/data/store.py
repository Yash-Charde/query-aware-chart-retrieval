"""Load cached embeddings into aligned arrays for training and evaluation."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from ..io import (
    load_charts,
    load_embeddings,
    load_queries,
    load_text_cache,
    read_lines,
)
from ..preprocess.reliability import FEATURE_NAMES, reliability_features


log = logging.getLogger(__name__)


def _lookup(cfg, source, field):
    """Load embeddings and return ID -> row mapping plus matrix."""

    loaded = load_embeddings(cfg, source, field)

    if loaded is None:
        return {}, None

    ids, emb = loaded

    return {
        cid: i
        for i, cid in enumerate(ids)
    }, emb


class ChartStore:
    """Load aligned chart representations.

    Normal/original mode:
        H_sem  = BGE(Qwen description)
        H_tab  = BGE(DePlot table)
        H_meta = BGE(metadata)
        R      = table reliability features

    CLIP semantic-only mode:
        H_sem  = CLIP image embedding
        H_tab  = dummy vectors (unused)
        H_meta = metadata if available, otherwise zeros
        R      = dummy vectors (unused)

    semantic_field can be changed with:
        --set semantic_field=clip_image

    semantic_only=True allows evaluation of zs_desc without
    requiring DePlot/table embeddings.
    """

    def __init__(
        self,
        cfg,
        sources,
        split=None,
        exclude=None,
        table_field="table",
        semantic_only=False,
    ):
        exclude = exclude or set()

        ids = []
        sem = []
        tab = []
        meta = []
        rel = []
        srcs = []
        paths = []

        semantic_field = cfg.get(
            "semantic_field",
            "desc",
        )

        log.info(
            "semantic field: %s | semantic_only=%s",
            semantic_field,
            semantic_only,
        )

        for source in sources:

            charts = [
                c
                for c in load_charts(cfg, source)
                if (
                    split is None
                    or c["split"] == split
                )
                and c["chart_id"] not in exclude
            ]

            # -------------------------------------------------
            # Semantic embeddings
            # -------------------------------------------------

            sem_ix, sem_emb = _lookup(
                cfg,
                source,
                semantic_field,
            )

            if sem_emb is None:
                raise FileNotFoundError(
                    f"missing {semantic_field} "
                    f"embeddings for {source}"
                )

            # -------------------------------------------------
            # Table embeddings
            # -------------------------------------------------

            if semantic_only:
                tab_ix = {}
                tab_emb = None
            else:
                tab_ix, tab_emb = _lookup(
                    cfg,
                    source,
                    table_field,
                )

                if tab_emb is None:
                    raise FileNotFoundError(
                        f"missing {table_field} "
                        f"embeddings for {source}"
                    )

            # -------------------------------------------------
            # Metadata embeddings
            # -------------------------------------------------

            meta_ix, meta_emb = _lookup(
                cfg,
                source,
                "meta",
            )

            # -------------------------------------------------
            # Text caches
            # -------------------------------------------------

            if semantic_only:
                tables = {}
                descs = {}
            else:
                tables = load_text_cache(
                    cfg,
                    source,
                    "deplot",
                    "table",
                )

                descs = load_text_cache(
                    cfg,
                    source,
                    "qwen_describe",
                    "text",
                )

            # -------------------------------------------------
            # Metadata dimension
            # -------------------------------------------------

            if meta_emb is not None:
                meta_dim = meta_emb.shape[1]
            elif tab_emb is not None:
                meta_dim = tab_emb.shape[1]
            else:
                meta_dim = sem_emb.shape[1]

            kept = 0

            # -------------------------------------------------
            # Align charts
            # -------------------------------------------------

            for c in charts:

                cid = c["chart_id"]

                # Semantic representation is always required.
                if cid not in sem_ix:
                    continue

                # Table representation is required only when
                # not running semantic-only evaluation.
                if (
                    not semantic_only
                    and cid not in tab_ix
                ):
                    continue

                kept += 1

                ids.append(cid)
                srcs.append(source)
                paths.append(c["image_path"])

                # ---------------------------------------------
                # Semantic vector
                # ---------------------------------------------

                sem.append(
                    sem_emb[
                        sem_ix[cid]
                    ]
                )

                # ---------------------------------------------
                # Table vector
                # ---------------------------------------------

                if semantic_only:

                    # Dummy value. zs_desc never uses H_tab.
                    tab.append(
                        np.zeros(
                            1,
                            dtype=np.float32,
                        )
                    )

                else:

                    tab.append(
                        tab_emb[
                            tab_ix[cid]
                        ]
                    )

                # ---------------------------------------------
                # Metadata vector
                # ---------------------------------------------

                if (
                    meta_emb is not None
                    and cid in meta_ix
                ):

                    meta.append(
                        meta_emb[
                            meta_ix[cid]
                        ]
                    )

                else:

                    meta.append(
                        np.zeros(
                            meta_dim,
                            dtype=np.float32,
                        )
                    )

                # ---------------------------------------------
                # Reliability features
                # ---------------------------------------------

                if semantic_only:

                    # Not used by zs_desc.
                    rel.append(
                        np.zeros(
                            len(FEATURE_NAMES),
                            dtype=np.float32,
                        )
                    )

                else:

                    if table_field == "gold_table":

                        table_text = c.get(
                            "gold_table"
                        )

                    else:

                        table_text = tables.get(
                            cid,
                            "",
                        )

                    rel.append(
                        reliability_features(
                            table_text or "",
                            descs.get(cid),
                        )
                    )

            # -------------------------------------------------
            # Missing chart reporting
            # -------------------------------------------------

            if kept < len(charts):

                missing = (
                    len(charts) - kept
                )

                if semantic_only:

                    log.warning(
                        "%s/%s: %d of %d charts lack "
                        "%s vectors and are left out",
                        source,
                        split,
                        missing,
                        len(charts),
                        semantic_field,
                    )

                else:

                    log.warning(
                        "%s/%s: %d of %d charts lack "
                        "%s or %s vectors and are left out",
                        source,
                        split,
                        missing,
                        len(charts),
                        semantic_field,
                        table_field,
                    )

        # -----------------------------------------------------
        # Validation
        # -----------------------------------------------------

        if not ids:

            raise ValueError(
                f"no charts loaded for "
                f"{sources} split={split}"
            )

        # -----------------------------------------------------
        # Final aligned arrays
        # -----------------------------------------------------

        self.ids = ids

        self.index = {
            cid: i
            for i, cid in enumerate(ids)
        }

        self.sources = np.array(
            srcs
        )

        self.image_paths = paths

        self.H_sem = np.stack(
            sem
        ).astype(
            np.float32
        )

        self.H_tab = np.stack(
            tab
        ).astype(
            np.float32
        )

        self.H_meta = np.stack(
            meta
        ).astype(
            np.float32
        )

        self.R = np.stack(
            rel
        ).astype(
            np.float32
        )

        self.feature_names = FEATURE_NAMES

        log.info(
            "ChartStore: %d charts | "
            "semantic=%s | "
            "semantic_dim=%d | "
            "table_dim=%d",
            len(self.ids),
            semantic_field,
            self.H_sem.shape[1],
            self.H_tab.shape[1],
        )

    def __len__(self):
        return len(self.ids)


class QuerySet:
    """Queries whose relevant charts are present in ChartStore.

    Default query embeddings:
        query = BGE query vectors

    CLIP experiment:
        query_embedding_field=clip_query
    """

    def __init__(
        self,
        cfg,
        sources,
        split,
        store: ChartStore,
    ):
        self.ids = []
        self.texts = []
        self.srcs = []
        self.kinds = []

        self.positives = []
        self.relevance = []
        self.candidates = []

        H = []

        dropped = 0

        query_field = cfg.get(
            "query_embedding_field",
            "query",
        )

        log.info(
            "query embedding field: %s",
            query_field,
        )

        for source in sources:

            q_ix, q_emb = _lookup(
                cfg,
                source,
                query_field,
            )

            if q_emb is None:

                raise FileNotFoundError(
                    f"missing {query_field} "
                    f"embeddings for {source}"
                )

            for q in load_queries(
                cfg,
                source,
            ):

                # ---------------------------------------------
                # Split filtering
                # ---------------------------------------------

                if (
                    split is not None
                    and q["split"] != split
                ):
                    continue

                # ---------------------------------------------
                # Relevant charts
                # ---------------------------------------------

                pos = [
                    store.index[c]
                    for c in q["positives"]
                    if c in store.index
                ]

                # ---------------------------------------------
                # Query must have both:
                #
                # 1. a relevant chart in ChartStore
                # 2. an embedding
                # ---------------------------------------------

                if (
                    not pos
                    or q["query_id"] not in q_ix
                ):

                    dropped += 1
                    continue

                grades = (
                    q.get("relevance")
                    or {}
                )

                # ---------------------------------------------
                # Metadata
                # ---------------------------------------------

                self.ids.append(
                    q["query_id"]
                )

                self.texts.append(
                    q["text"]
                )

                self.srcs.append(
                    source
                )

                self.kinds.append(
                    q.get("kind")
                )

                # ---------------------------------------------
                # Positives
                # ---------------------------------------------

                self.positives.append(
                    pos
                )

                # ---------------------------------------------
                # Relevance grades
                # ---------------------------------------------

                self.relevance.append(
                    {
                        store.index[c]:
                        float(
                            grades.get(
                                c,
                                1.0,
                            )
                        )
                        for c in q["positives"]
                        if c in store.index
                    }
                )

                # ---------------------------------------------
                # Optional CRBench candidate group
                # ---------------------------------------------

                cands = (
                    q.get("extra")
                    or {}
                ).get(
                    "candidates"
                )

                if cands:

                    cands = [
                        store.index[c]
                        for c in cands
                        if c in store.index
                    ]

                else:

                    cands = []

                self.candidates.append(
                    cands
                    if len(cands) > 1
                    else None
                )

                # ---------------------------------------------
                # Query embedding
                # ---------------------------------------------

                H.append(
                    q_emb[
                        q_ix[
                            q["query_id"]
                        ]
                    ]
                )

        # -----------------------------------------------------
        # Logging
        # -----------------------------------------------------

        if dropped:

            log.warning(
                "%s/%s: dropped %d queries "
                "whose charts or embeddings "
                "are missing",
                sources,
                split,
                dropped,
            )

        # -----------------------------------------------------
        # Validation
        # -----------------------------------------------------

        if not self.ids:

            raise ValueError(
                f"no queries loaded for "
                f"{sources} split={split}"
            )

        # -----------------------------------------------------
        # Query matrix
        # -----------------------------------------------------

        self.H = np.stack(
            H
        ).astype(
            np.float32
        )

        self.srcs = np.array(
            self.srcs
        )

        log.info(
            "QuerySet: %d queries | "
            "field=%s | dim=%d",
            len(self.ids),
            query_field,
            self.H.shape[1],
        )

    def __len__(self):
        return len(self.ids)


def excluded_ids(
    cfg,
) -> set[str]:
    """Return chart IDs excluded during preprocessing."""

    return read_lines(
        Path(
            cfg.paths.processed
        )
        / "excluded_charts.txt"
    )
