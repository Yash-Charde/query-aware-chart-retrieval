# Final Experimental Results

## CRBench Full-Corpus Evaluation

Evaluation uses 326 CRBench queries against 21,862 charts.

### Reference and reproduced baselines

| Method | R@1 | R@5 | R@10 | MRR | Notes |
|---|---:|---:|---:|---:|---|
| ChartFinder | 45.10 | - | 82.50 | 58.90 | Published/reference result |
| CLIP-B/16 | 10.70 | 23.30 | 26.70 | 16.50 | Frozen baseline |
| Long-CLIP-L | 41.10 | 69.94 | 79.14 | 54.82 | Frozen baseline |
| LCFT | 43.87 | 75.77 | 82.52 | 57.57 | Fine-tuned Long-CLIP baseline |
| LCFT without hard negatives | 42.90 | 75.80 | 82.80 | 57.90 | Fine-tuning ablation |
| Qwen Description + BGE | 49.69 | 80.98 | 87.12 | 63.28 | Frozen description baseline |
| Long-CLIP + Description | **51.23** | **85.28** | **93.25** | **66.22** | Correct two-query-space fusion |

## Data-Aware Experiments

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| CLIP-B/16 + DePlot query gate | 4.90 | 14.70 | 20.20 | 10.10 |
| Long-CLIP + DePlot query gate | 23.30 | 52.50 | 64.10 | 36.50 |
| Selective LCFT + DePlot | 42.02 | 72.39 | 81.90 | 55.70 |
| Long-CLIP + Description baseline | **51.23** | **85.28** | **93.25** | **66.22** |
| Long-CLIP + Description + trained DePlot gate | 35.58 | 78.22 | 88.65 | 54.32 |

## Long-CLIP + Description vs. ChartFinder

| Metric | ChartFinder | Long-CLIP + Description | Difference |
|---|---:|---:|---:|
| R@1 | 45.10 | **51.23** | **+6.13** |
| R@10 | 82.50 | **93.25** | **+10.75** |
| MRR | 58.90 | **66.22** | **+7.32** |

The Long-CLIP + description fusion is a strong reproduced/extended baseline and should not be presented as the novel data-aware contribution.

## Validation Evidence for DePlot

### ChartQA

Semantic baseline:

- R@1: 20.69
- MRR: 28.56

Best semantic + DePlot reranking:

- K = 20
- semantic weight = 0.50
- R@1: 23.93
- MRR: 31.97

Improvement:

- R@1: +3.24
- MRR: +3.41

### Statista

Semantic baseline:

- R@1: 17.40
- MRR: 25.38

Best semantic + DePlot reranking:

- K = 20
- semantic weight = 0.50
- R@1: 20.20
- MRR: 28.46

Improvement:

- R@1: +2.80
- MRR: +3.08

### Pew

Semantic baseline:

- R@1: 78.85
- MRR: 85.07

Best tested reranking:

- K = 20
- semantic weight = 0.95
- R@1: 76.78
- MRR: 83.97

DePlot therefore did not improve the strong semantic baseline on Pew.

## Query-Aware Gate Training

Training/validation data:

- ChartQA: 957 examples
- Statista: 4,851 examples
- Pew: 676 examples
- Total: 6,484 examples

Queries for which some DePlot contribution improved validation ranking:

- ChartQA: 19.54%
- Statista: 22.72%
- Pew: 6.36%

Leave-one-source-out gate evaluation:

- Pew AUC: 0.7713
- Statista AUC: 0.5933
- ChartQA AUC: 0.6758
- Overall cross-source AUC: 0.6126

Validation:

- Semantic baseline R@1: 24.29
- Semantic baseline MRR: 32.07
- Best selective R@1: 25.14
- Best selective MRR: 33.61
- Selected threshold: 0.35

Thus gate training improved held-out validation retrieval.

## CRBench Generalization

Despite the validation improvement, the trained gate failed to generalize to CRBench.

Baseline:

- R@1: 51.23
- R@5: 85.28
- R@10: 93.25
- MRR: 66.22

Trained query-aware DePlot gate:

- R@1: 35.58
- R@5: 78.22
- R@10: 88.65
- MRR: 54.32

Difference:

- R@1: -15.65
- R@5: -7.06
- R@10: -4.60
- MRR: -11.90

Gate diagnostics:

- Selected DePlot: 307 / 326 queries (94.17%)
- Helped: 41
- Hurt: 140
- Unchanged: 126
- Help precision: 13.36%

### CRBench query-type breakdown

Precise:

- Baseline R@1: 52.31
- Gate R@1: 37.44
- Baseline MRR: 67.73
- Gate MRR: 56.26

Fuzzy:

- Baseline R@1: 49.62
- Gate R@1: 32.82
- Baseline MRR: 63.98
- Gate MRR: 51.43

## Main Finding

Explicit DePlot/table evidence can improve retrieval when applied to some datasets and queries, as demonstrated on ChartQA and Statista validation.

However, its utility is strongly distribution-dependent. A query-aware gate trained on ChartQA, Statista, and Pew improved held-out validation metrics but transferred poorly to CRBench.

The results indicate that blindly or aggressively incorporating explicit table evidence can damage a strong semantic chart retriever under domain shift.

A key challenge for future work is therefore not simply extracting more chart data, but reliably estimating when structured data evidence should influence retrieval.
