import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATA_DIR = Path("results/selector_validation")
OUT_DIR = Path("runs/deplot_selector")

CONFIG = "k50_a0.70"

FEATURE_NAMES = [
    "lc_top_score",
    "lc_margin_12",
    "lc_margin_15",
    "lc_std",
    "table_top_score",
    "table_margin_12",
    "table_std",
    "agreement",
    "table_coverage",
]


def load_jsonl(path):
    rows = []

    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(
                    json.loads(line)
                )

    return rows


def main():

    files = [
        DATA_DIR / "chartqa_val.jsonl",
        DATA_DIR / "c2t_statista_val.jsonl",
        DATA_DIR / "c2t_pew_val.jsonl",
    ]

    rows = []

    for path in files:
        rows.extend(
            load_jsonl(path)
        )

    print("Validation queries:", len(rows))

    X = []
    y = []
    groups = []

    baseline_ranks = []
    reranked_ranks = []

    for row in rows:

        features = row["features_k50"]

        X.append(
            [
                float(features[name])
                for name in FEATURE_NAMES
            ]
        )

        baseline_rank = int(
            row["baseline_rank"]
        )

        reranked_rank = int(
            row["configs"][CONFIG]["rank"]
        )

        # Selector should rerank only when
        # doing so improves the rank.
        label = int(
            reranked_rank < baseline_rank
        )

        y.append(label)

        groups.append(
            row["source"]
        )

        baseline_ranks.append(
            baseline_rank
        )

        reranked_ranks.append(
            reranked_rank
        )

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=np.int64,
    )

    groups = np.asarray(groups)

    baseline_ranks = np.asarray(
        baseline_ranks
    )

    reranked_ranks = np.asarray(
        reranked_ranks
    )

    print(
        "Feature matrix:",
        X.shape,
    )

    print(
        "Queries helped by reranking:",
        int(y.sum()),
        "/",
        len(y),
        f"({100*y.mean():.2f}%)",
    )

    print()
    print("Help rate by source:")

    for source in np.unique(groups):

        mask = groups == source

        print(
            source,
            f"{100*y[mask].mean():.2f}%",
            f"({y[mask].sum()}/{mask.sum()})",
        )

    # --------------------------------------------------
    # Leave-one-dataset-out validation
    # --------------------------------------------------

    print()
    print(
        "========================================"
    )
    print(
        "LEAVE-ONE-SOURCE-OUT"
    )
    print(
        "========================================"
    )

    probabilities = np.zeros(
        len(y),
        dtype=np.float32,
    )

    gkf = GroupKFold(
        n_splits=3
    )

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        gkf.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        model = Pipeline(
            [
                (
                    "scale",
                    StandardScaler(),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

        model.fit(
            X[train_idx],
            y[train_idx],
        )

        probabilities[test_idx] = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

        test_source = np.unique(
            groups[test_idx]
        )

        print(
            "Fold",
            fold,
            "held out:",
            ",".join(test_source),
        )

    auc = roc_auc_score(
        y,
        probabilities,
    )

    print()
    print(
        "Cross-source ROC-AUC:",
        f"{auc:.4f}",
    )

    # --------------------------------------------------
    # Choose threshold on validation only
    # --------------------------------------------------

    print()
    print(
        "| threshold | selected | R@1 | "
        "R@5 | R@10 | MRR |"
    )

    print(
        "|---:|---:|---:|---:|---:|---:|"
    )

    best_threshold = None
    best_mrr = -1

    thresholds = np.arange(
        0.30,
        0.81,
        0.05,
    )

    for threshold in thresholds:

        selected = (
            probabilities >= threshold
        )

        final_ranks = np.where(
            selected,
            reranked_ranks,
            baseline_ranks,
        )

        r1 = np.mean(
            final_ranks <= 1
        )

        r5 = np.mean(
            final_ranks <= 5
        )

        r10 = np.mean(
            final_ranks <= 10
        )

        mrr = np.mean(
            1.0 / final_ranks
        )

        print(
            f"| {threshold:.2f} "
            f"| {100*selected.mean():.2f}% "
            f"| {100*r1:.2f} "
            f"| {100*r5:.2f} "
            f"| {100*r10:.2f} "
            f"| {100*mrr:.2f} |"
        )

        if mrr > best_mrr:

            best_mrr = mrr
            best_threshold = float(
                threshold
            )

    print()
    print(
        "Selected threshold:",
        best_threshold,
    )

    # --------------------------------------------------
    # Diagnostics
    # --------------------------------------------------

    predictions = (
        probabilities
        >= best_threshold
    )

    print(
        "Selector accuracy:",
        f"{accuracy_score(y, predictions):.4f}",
    )

    print(
        "Selector precision:",
        f"{precision_score(y, predictions, zero_division=0):.4f}",
    )

    print(
        "Selector recall:",
        f"{recall_score(y, predictions, zero_division=0):.4f}",
    )

    # --------------------------------------------------
    # Train final selector on all validation data
    # --------------------------------------------------

    final_model = Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    final_model.fit(
        X,
        y,
    )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUT_DIR / "selector.pkl",
        "wb",
    ) as f:

        pickle.dump(
            final_model,
            f,
        )

    metadata = {
        "config": CONFIG,
        "top_k": 50,
        "alpha": 0.70,
        "threshold":
            best_threshold,
        "features":
            FEATURE_NAMES,
        "validation_queries":
            len(rows),
        "cross_source_auc":
            float(auc),
    }

    with open(
        OUT_DIR / "metadata.json",
        "w",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
        )

    print()
    print(
        "Saved:",
        OUT_DIR / "selector.pkl",
    )

    print(
        "Saved:",
        OUT_DIR / "metadata.json",
    )


if __name__ == "__main__":
    main()
