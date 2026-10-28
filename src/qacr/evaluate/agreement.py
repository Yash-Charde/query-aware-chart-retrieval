"""Cohen's kappa between two annotators' query-type labels.

    python -m qacr.evaluate.agreement data/annotations/qtypes_annotator1.csv data/annotations/qtypes_annotator2.csv

Both files have columns query_id,qtype. Agree on disagreements, then save the final
labels as data/annotations/crbench_qtypes.csv (used by qacr.evaluate.run).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter


def cohens_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    args = p.parse_args()
    read = lambda f: {r["query_id"]: r["qtype"].strip().lower() for r in csv.DictReader(open(f)) if r.get("qtype")}
    la, lb = read(args.a), read(args.b)
    common = sorted(set(la) & set(lb))
    a, b = [la[q] for q in common], [lb[q] for q in common]
    print(f"{len(common)} queries labelled by both, raw agreement "
          f"{sum(x == y for x, y in zip(a, b)) / len(common):.3f}, Cohen's kappa {cohens_kappa(a, b):.3f}")
    for q, x, y in zip(common, a, b):
        if x != y:
            print(f"  disagree {q}: {x} vs {y}")


if __name__ == "__main__":
    main()
