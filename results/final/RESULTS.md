# Final Experimental Results

## CRBench Full-Corpus Evaluation

Evaluation uses **326 CRBench queries against 21,862 charts**.

Unless explicitly labeled as a published/reference result, the numbers below were produced by the evaluation and experimental scripts in this branch.

### Reference and Reproduced Baselines

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Notes |
|---|---:|---:|---:|---:|---:|---|
| ChartFinder | 45.10 | 78.20 | 82.50 | 58.90 | 64.70 | Published/reference result |
| CLIP-B/16 | 10.70 | 23.30 | 26.70 | 16.50 | 18.50 | Frozen baseline |
| Long-CLIP-L | 41.10 | 69.94 | 79.14 | 54.82 | 60.00 | Frozen baseline |
| LCFT | 43.87 | 75.77 | 82.52 | 57.57 | 63.20 | Fine-tuned Long-CLIP baseline |
| LCFT without hard negatives | 42.90 | 75.80 | 82.80 | 57.90 | 63.50 | Fine-tuning ablation |
| Qwen Description + BGE | 49.69 | 80.98 | 87.12 | 63.28 | 68.50 | Frozen description baseline |
| **Long-CLIP + Description** | **51.23** | **85.28** | **93.25** | **66.22** | — | Strong two-space semantic baseline |

The Long-CLIP + Description result is computed using two compatible query/representation spaces:

- Long-CLIP query embeddings are compared with Long-CLIP image embeddings.
- BGE query embeddings are compared with BGE Qwen-description embeddings.
- The two score vectors are independently z-normalized per query and combined with equal weight.

The Long-CLIP + Description fusion is treated as a strong semantic baseline and is **not claimed as the novel data-aware contribution of this work**.

---

## Long-CLIP + Description vs. ChartFinder

| Metric | ChartFinder | Long-CLIP + Description | Difference |
|---|---:|---:|---:|
| R@1 | 45.10 | **51.23** | **+6.13** |
| R@5 | 78.20 | **85.28** | **+7.08** |
| R@10 | 82.50 | **93.25** | **+10.75** |
| MRR | 58.90 | **66.22** | **+7.32** |

The strong semantic baseline exceeds the ChartFinder reference values on the reported Recall and MRR metrics in this evaluation setup.

---

## Data-Aware Experiments

| Method | R@1 | R@5 | R@10 | MRR | Main Finding |
|---|---:|---:|---:|---:|---|
| CLIP-B/16 baseline | 10.70 | 23.30 | 26.70 | 16.50 | Initial frozen visual-semantic baseline |
| CLIP-B/16 + DePlot query gate | 4.90 | 14.70 | 20.20 | 10.10 | Global table fusion hurts full-corpus retrieval |
| Long-CLIP baseline | 41.10 | 69.90 | 78.80 | 54.80 | Stronger visual-semantic encoder |
| Long-CLIP + DePlot query gate | 23.30 | 52.50 | 64.10 | 36.50 | Global table fusion again hurts |
| LCFT baseline | 43.87 | 75.77 | 82.52 | 57.57 | Fine-tuned Long-CLIP |
| Selective LCFT + DePlot | 42.02 | 72.39 | 81.90 | 55.70 | Selective reranking does not improve CRBench |
| **Long-CLIP + Description baseline** | **51.23** | **85.28** | **93.25** | **66.22** | Strong semantic candidate generator |
| Long-CLIP + Description + trained DePlot gate | 35.58 | 78.22 | 88.65 | 54.32 | Learned routing fails under CRBench domain shift |

---

## Local Discrimination Finding

The CLIP-B/16 + DePlot experiment reveals an important difference between global retrieval and local discrimination.

CLIP-B/16 baseline:

- Full-corpus R@1: **10.70**
- CRBench Group Top-1: **27.30**

CLIP-B/16 + DePlot query gate:

- Full-corpus R@1: **4.90**
- CRBench Group Top-1: **37.40**

Therefore:

- Group Top-1 improves by **+10.10 percentage points**.
- Full-corpus R@1 decreases by **-5.80 percentage points**.

This suggests that structured table evidence can help distinguish among locally similar charts while damaging global retrieval when applied too aggressively.

---

## Long-CLIP + Description + DePlot Validation

DePlot candidate reranking was evaluated using **non-CRBench validation data**.

The semantic candidate generator combines Long-CLIP and Qwen/BGE description retrieval.

The DePlot representation is then used only to rerank the top semantic candidates.

### Validation Results

| Dataset | Semantic R@1 | Data-Aware R@1 | Change | Semantic MRR | Data-Aware MRR | Best Configuration |
|---|---:|---:|---:|---:|---:|---|
| ChartQA | 20.69 | **23.93** | **+3.24** | 28.56 | **31.97** | K=20, alpha=0.50 |
| Statista | 17.40 | **20.20** | **+2.80** | 25.38 | **28.46** | K=20, alpha=0.50 |
| Pew | **78.85** | 76.78 | **-2.07** | **85.07** | 83.97 | K=20, alpha=0.95 |

### ChartQA

Semantic baseline:

- R@1: **20.69**
- R@5: **36.05**
- R@10: **42.95**
- MRR: **28.56**

Best DePlot reranking:

- R@1: **23.93**
- R@5: **40.13**
- R@10: **46.19**
- MRR: **31.97**

Improvements:

- R@1: **+3.24**
- R@5: **+4.08**
- R@10: **+3.24**
- MRR: **+3.41**

### Statista

Semantic baseline:

- R@1: **17.40**
- R@5: **32.55**
- R@10: **41.02**
- MRR: **25.38**

Best DePlot reranking:

- R@1: **20.20**
- R@5: **36.90**
- R@10: **44.59**
- MRR: **28.46**

Improvements:

- R@1: **+2.80**
- R@5: **+4.35**
- R@10: **+3.57**
- MRR: **+3.08**

### Pew

Semantic baseline:

- R@1: **78.85**
- R@5: **91.57**
- R@10: **95.27**
- MRR: **85.07**

Best tested DePlot configuration:

- R@1: **76.78**
- MRR: **83.97**
- K: **20**
- semantic alpha: **0.95**

Pew therefore favors almost entirely semantic retrieval.

### Validation Interpretation

ChartQA and Statista independently select substantial table contribution, while Pew strongly favors the semantic representation.

This demonstrates that the usefulness of explicit table evidence is **distribution-dependent**.

---

## Query-Aware Gate Training

A query-aware gate was trained to predict when DePlot evidence should influence the strong Long-CLIP + Description ranking.

### Gate Training Data

| Dataset | Examples | Queries Helped by DePlot |
|---|---:|---:|
| ChartQA | 957 | 19.54% |
| Statista | 4,851 | 22.72% |
| Pew | 676 | 6.36% |
| **Total** | **6,484** | — |

The majority of queries prefer semantic-only retrieval.

Approximately one-fifth of ChartQA and Statista queries benefit from some table contribution, while only a small fraction of Pew queries benefit.

### Gate Features

The lightweight gate uses retrieval-time features including:

- semantic top score
- semantic top-1/top-2 margin
- semantic top-1/top-5 margin
- semantic score dispersion
- table top score
- table top-1/top-2 margin
- table score dispersion
- semantic/table top-result agreement
- table coverage

---

## Leave-One-Source-Out Gate Validation

The gate was evaluated using leave-one-source-out validation.

| Held-Out Source | ROC-AUC |
|---|---:|
| ChartQA | 0.6758 |
| Statista | 0.5933 |
| Pew | 0.7713 |
| **Overall** | **0.6126** |

### Retrieval Performance

| Method | R@1 | MRR |
|---|---:|---:|
| Semantic baseline | 24.29 | 32.07 |
| **Query-aware gate** | **25.14** | **33.61** |

The trained gate therefore produces a modest improvement under held-out-source validation.

The final routing threshold and reranking parameters were selected using this non-CRBench validation procedure before final CRBench evaluation.

---

## Final CRBench Gate Generalization

The validation improvement does **not** transfer to CRBench.

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| **Long-CLIP + Description** | **51.23** | **85.28** | **93.25** | **66.22** |
| Query-Aware DePlot Gate | 35.58 | 78.22 | 88.65 | 54.32 |
| Difference | **-15.65** | **-7.06** | **-4.60** | **-11.90** |

### Gate Diagnostics

The gate selects DePlot reranking for:

- **307 / 326 queries**
- **94.17%** of CRBench queries

Among the selected queries:

- Helped: **41**
- Hurt: **140**
- Unchanged: **126**

Help precision:

- **13.36%**

The gate therefore substantially overestimates when table evidence will be useful under the CRBench distribution.

---

## Query-Type Breakdown

| Query Type | Baseline R@1 | Gate R@1 | Baseline MRR | Gate MRR |
|---|---:|---:|---:|---:|
| Precise | **52.31** | 37.44 | **67.73** | 56.26 |
| Fuzzy | **49.62** | 32.82 | **63.98** | 51.43 |

The degradation occurs for both query types.

Therefore, the failure cannot be attributed solely to fuzzy or semantically ambiguous queries.

---

## Main Finding

Explicit structured chart data can improve retrieval, but its usefulness is strongly distribution-dependent.

DePlot reranking improves the strong semantic baseline on ChartQA and Statista validation.

However:

- Pew largely favors semantic-only retrieval.
- Global DePlot fusion hurts CRBench retrieval.
- Selective reranking does not improve the strong CRBench baseline.
- A trained query-aware gate improves held-out validation retrieval but fails under CRBench domain shift.

The central challenge is therefore not simply extracting structured chart information.

It is:

> **Reliably determining when structured chart evidence is trustworthy and relevant enough to modify a strong semantic ranking under domain shift.**

---

## Strongest Result

The strongest CRBench result in the current experimental setup is the frozen two-space **Long-CLIP + Qwen-description semantic fusion**:

| Metric | Result |
|---|---:|
| R@1 | **51.23** |
| R@5 | **85.28** |
| R@10 | **93.25** |
| MRR | **66.22** |

This exceeds the ChartFinder reference values used in this project for R@1, R@5, R@10, and MRR.

The Long-CLIP + Description result is treated as a **strong semantic baseline**, not as the novel data-aware contribution.

The data-aware contribution consists of the DePlot fusion, reranking, validation, learned-routing, and cross-domain generalization experiments documented above.
