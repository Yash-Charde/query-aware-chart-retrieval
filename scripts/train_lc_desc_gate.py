import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

DATA = Path("results/lc_desc_gate_data")
OUT = Path("runs/lc_desc_gate")

FILES = [
    DATA / "chartqa_val.jsonl",
    DATA / "c2t_statista_val.jsonl",
    DATA / "c2t_pew_val.jsonl",
]

FEATURES = [
    "semantic_top_score",
    "semantic_margin_12",
    "semantic_margin_15",
    "semantic_std",
    "table_top_score",
    "table_margin_12",
    "table_std",
    "agreement",
    "table_coverage",
]


def load_jsonl(path):
    with open(path) as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def evaluate_ranks(ranks):
    ranks = np.asarray(ranks)

    return {
        "r1": np.mean(ranks <= 1),
        "r5": np.mean(ranks <= 5),
        "r10": np.mean(ranks <= 10),
        "mrr": np.mean(1.0 / ranks),
    }


def main():

    rows = []

    for path in FILES:
        rows.extend(load_jsonl(path))

    print("Examples:", len(rows))

    X = []
    y = []
    groups = []

    baseline = []
    reranked = []

    for row in rows:

        f = row["features"]

        X.append([
            float(f[name])
            for name in FEATURES
        ])

        # 1 = some DePlot contribution genuinely
        # improves this query.
        y.append(
            int(row["helped"])
        )

        groups.append(
            row["source"]
        )

        baseline_rank = int(
            row["baseline_rank"]
        )

        # Fixed intervention chosen from validation:
        # K=20, alpha=0.50.
        rank_050 = int(
            row["alpha_ranks"]["0.50"]
        )

        baseline.append(
            baseline_rank
        )

        reranked.append(
            rank_050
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

    baseline = np.asarray(
        baseline
    )

    reranked = np.asarray(
        reranked
    )

    print(
        "Positive examples:",
        y.sum(),
        "/",
        len(y),
        f"({100*y.mean():.2f}%)",
    )

    print()
    print("Positive rate by source")

    for source in np.unique(groups):
        mask = groups == source

        print(
            source,
            f"{100*y[mask].mean():.2f}%"
        )

    # ==========================================
    # Leave-one-source-out predictions
    # ==========================================

    probabilities = np.zeros(
        len(rows),
        dtype=np.float32,
    )

    print()
    print("=" * 50)
    print("LEAVE-ONE-SOURCE-OUT")
    print("=" * 50)

    for held_out in np.unique(groups):

        test_idx = np.where(
            groups == held_out
        )[0]

        train_idx = np.where(
            groups != held_out
        )[0]

        model = Pipeline([
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ])

        model.fit(
            X[train_idx],
            y[train_idx],
        )

        probabilities[test_idx] = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

        auc = roc_auc_score(
            y[test_idx],
            probabilities[test_idx],
        )

        print(
            held_out,
            "AUC =",
            f"{auc:.4f}",
        )

    overall_auc = roc_auc_score(
        y,
        probabilities,
    )

    print()
    print(
        "Overall cross-source AUC:",
        f"{overall_auc:.4f}",
    )

    # ==========================================
    # Threshold selection
    # ==========================================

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

    for threshold in np.arange(
        0.30,
        0.81,
        0.05,
    ):

        selected = (
            probabilities >= threshold
        )

        final_ranks = np.where(
            selected,
            reranked,
            baseline,
        )

        m = evaluate_ranks(
            final_ranks
        )

        print(
            f"| {threshold:.2f} "
            f"| {100*selected.mean():.2f}% "
            f"| {100*m['r1']:.2f} "
            f"| {100*m['r5']:.2f} "
            f"| {100*m['r10']:.2f} "
            f"| {100*m['mrr']:.2f} |"
        )

        if m["mrr"] > best_mrr:

            best_mrr = m["mrr"]
            best_threshold = float(
                threshold
            )

    # Baseline for comparison.
    base = evaluate_ranks(
        baseline
    )

    print()
    print("=" * 50)
    print("VALIDATION SUMMARY")
    print("=" * 50)

    print(
        "Semantic baseline R@1:",
        f"{100*base['r1']:.2f}",
    )

    print(
        "Semantic baseline MRR:",
        f"{100*base['mrr']:.2f}",
    )

    print(
        "Selected threshold:",
        best_threshold,
    )

    print(
        "Best selective MRR:",
        f"{100*best_mrr:.2f}",
    )

    # ==========================================
    # Final gate trained on all validation data
    # ==========================================

    final_model = Pipeline([
        (
            "scale",
            StandardScaler(),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    final_model.fit(
        X,
        y,
    )

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUT / "gate.pkl",
        "wb",
    ) as f:

        pickle.dump(
            final_model,
            f,
        )

    metadata = {
        "top_k": 20,
        "rerank_alpha": 0.50,
        "threshold": best_threshold,
        "features": FEATURES,
        "examples": len(rows),
        "positive_rate": float(
            y.mean()
        ),
        "cross_source_auc": float(
            overall_auc
        ),
        "baseline_r1": float(
            base["r1"]
        ),
        "baseline_mrr": float(
            base["mrr"]
        ),
        "best_selective_mrr": float(
            best_mrr
        ),
    }

    with open(
        OUT / "metadata.json",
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
        OUT / "gate.pkl",
    )

    print(
        "Saved:",
        OUT / "metadata.json",
    )


if __name__ == "__main__":
    main()
