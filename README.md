# Query-Aware Data-Aware Chart Retrieval

## Overview

This project investigates chart retrieval using complementary visual-semantic, textual, and structured-data representations.

The central research question is:

> **Can explicit chart-data representations improve a strong semantic chart retriever, particularly when charts are semantically or visually similar?**

The system evaluates several representations:

- CLIP ViT-B/16
- Long-CLIP
- fine-tuned Long-CLIP
- Qwen-generated chart descriptions encoded with BGE
- DePlot-extracted chart tables encoded with BGE
- query-aware fusion and reranking methods

Experiments are conducted using ChartQA, Chart-to-Text Statista, Chart-to-Text Pew, and CRBench.

The final CRBench evaluation uses **326 queries against 21,862 candidate charts**.

---

# 1. Retrieval Representations

## 1.1 CLIP ViT-B/16

CLIP provides a shared visual-textual embedding space.

Chart images are encoded using the CLIP image encoder, while queries are encoded using the corresponding CLIP text encoder.

Retrieval is performed using cosine similarity between query and chart embeddings.

CLIP ViT-B/16 serves as the initial visual-semantic baseline.

---

## 1.2 Long-CLIP

Long-CLIP provides a stronger visual-semantic representation than the original CLIP ViT-B/16 model.

The retrieval process is:

```text
Query
  |
  v
Long-CLIP text encoder
  |
  v
Query embedding
  |
  | cosine similarity
  v
Long-CLIP chart-image embeddings
  |
  v
Ranked charts
```

Long-CLIP substantially improves full-corpus CRBench retrieval compared with CLIP ViT-B/16.

---

## 1.3 Qwen Chart Descriptions

A second semantic representation is constructed by generating textual descriptions of chart images.

```text
Chart image
    |
    v
Qwen
    |
    v
Chart description
    |
    v
BGE
    |
    v
Description embedding
```

Queries are independently encoded using BGE.

Retrieval therefore compares:

```text
BGE(query)
    |
    | cosine similarity
    v
BGE(chart description)
```

This representation captures semantic information that may not be adequately represented by visual embeddings alone.

---

## 1.4 DePlot Table Representation

DePlot is used to recover structured chart data from chart images.

```text
Chart image
    |
    v
DePlot
    |
    v
Extracted table
    |
    v
BGE
    |
    v
Table embedding
```

Queries are encoded with BGE and compared with these table embeddings.

The table representation is intended to make retrieval more sensitive to the actual data contained in a chart rather than relying only on appearance or semantic descriptions.

---

# 2. Two-Space Semantic Retrieval

Long-CLIP and BGE representations exist in different embedding spaces.

Therefore, Long-CLIP query embeddings must be compared only with Long-CLIP chart-image embeddings, while BGE query embeddings must be compared only with BGE description or table embeddings.

The two semantic similarities are computed independently:

```text
Long-CLIP query
       |
       v
Long-CLIP image similarity
       |
       +------------------+
                          |
                          v
                    Score fusion
                          ^
                          |
       +------------------+
       |
BGE query
       |
       v
BGE description similarity
```

For the strong semantic baseline, each score vector is independently normalized using a per-query z-score.

The final semantic score is:

```text
semantic_score =
    0.5 * z(LongCLIP_score)
  + 0.5 * z(description_score)
```

This avoids directly combining incompatible embedding vectors.

---

# 3. Datasets

The experiments use four chart datasets.

## ChartQA

ChartQA contains chart images paired with natural-language questions.

It provides a mixture of visual, semantic, and data-dependent queries.

## Chart-to-Text Statista

The Statista portion of Chart-to-Text contains charts and associated textual information from Statista.

## Chart-to-Text Pew

The Pew portion contains charts originating from Pew Research.

## CRBench

CRBench is used as the final cross-domain retrieval benchmark.

The final evaluation contains:

- **326 queries**
- **21,862 candidate charts**

CRBench therefore provides a substantially harder full-corpus retrieval setting than controlled candidate-group evaluation.

---

# 4. Evaluation Metrics

Retrieval performance is measured using:

- Recall@1
- Recall@5
- Recall@10
- Mean Reciprocal Rank (MRR)
- nDCG@10 where available
- Group Top-1 for the CRBench five-chart look-alike groups

Recall@K measures whether the relevant chart appears within the first K retrieved charts.

MRR gives greater weight to systems that rank the correct chart near the top of the retrieval list.

---

# 5. CRBench Baselines

The following results summarize full-corpus CRBench retrieval.

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| ChartFinder (reference) | 45.10 | — | 82.50 | 58.90 |
| CLIP ViT-B/16 | 10.70 | 23.30 | 26.70 | 16.50 |
| Long-CLIP-L | 41.10 | 69.94 | 79.14 | 54.82 |
| Fine-tuned Long-CLIP (LCFT) | 43.87 | 75.77 | 82.52 | 57.57 |
| Fine-tuned Long-CLIP without hard negatives | 42.90 | 75.80 | 82.80 | 57.90 |
| Qwen Description + BGE | 49.69 | 80.98 | 87.12 | 63.28 |
| **Long-CLIP + Description** | **51.23** | **85.28** | **93.25** | **66.22** |

The strongest semantic baseline in the current experimental setup is the two-space **Long-CLIP + Description** fusion.

Compared with the ChartFinder reference values used in this project, it achieves:

- **+6.13 percentage points Recall@1**
- **+10.75 percentage points Recall@10**
- **+7.32 percentage points MRR**

The Long-CLIP + Description combination is treated as a strong semantic baseline rather than as the novel data-aware contribution of this work.

---

# 6. CLIP + DePlot Query-Aware Fusion

The initial data-aware architecture combined a visual-semantic representation with the DePlot table representation using a learned query-aware gate.

Conceptually:

```text
                  Query
                 /     \
                /       \
               v         v
          CLIP query   BGE query
               |         |
               v         v
        image score   table score
               \         /
                \       /
                 v     v
              query-aware
                  gate
                   |
                   v
              final score
```

The goal was to allow the model to determine how much visual-semantic versus structured-data information should be trusted for each query.

---

# 7. Initial Data-Aware CRBench Results

The initial global-fusion experiments showed that DePlot could improve some local discrimination behavior while substantially damaging full-corpus retrieval.

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| CLIP-B/16 baseline | 10.70 | 23.30 | 26.70 | 16.50 |
| CLIP-B/16 + DePlot query gate | 4.90 | 14.70 | 20.20 | 10.10 |
| Long-CLIP baseline | 41.10 | 69.90 | 78.80 | 54.80 |
| Long-CLIP + DePlot query gate | 23.30 | 52.50 | 64.10 | 36.50 |

For CLIP-B/16, however, the controlled CRBench five-chart Group Top-1 metric increased from:

```text
27.3% -> 37.4%
```

while full-corpus Recall@1 decreased from:

```text
10.7% -> 4.9%
```

This suggests an important distinction:

> Structured chart information can help distinguish locally similar charts while simultaneously damaging global retrieval when applied too aggressively.

This motivated candidate-level reranking rather than global score fusion.

---

# 8. Fine-Tuned Long-CLIP Experiments

Fine-tuned Long-CLIP representations were also evaluated.

## With Hard Negatives

```text
R@1:     43.87
R@5:     75.77
R@10:    82.52
MRR:     57.57
nDCG@10: 63.2
```

## Without Hard Negatives

```text
R@1:     42.90
R@5:     75.80
R@10:    82.80
MRR:     57.90
nDCG@10: 63.5
```

Hard-negative fine-tuning improves Recall@1, while the no-hard-negative model is slightly stronger on several deeper-ranking metrics.

Neither model exceeds the Long-CLIP + Description semantic baseline.

---

# 9. Candidate-Level DePlot Reranking

Because global fusion degraded retrieval, DePlot was next evaluated only over the top candidates retrieved by the semantic model.

The architecture becomes:

```text
Query
  |
  v
Strong semantic retrieval
  |
  v
Top-K candidates
  |
  v
DePlot table evidence
  |
  v
Candidate reranking
```

The goal is to preserve strong global semantic retrieval while using structured data only for fine-grained candidate discrimination.

---

# 10. Long-CLIP + Description Semantic Baseline

The strongest semantic candidate generator combines:

1. Long-CLIP image similarity
2. Qwen/BGE description similarity

The two scores are independently z-normalized and combined equally.

On CRBench:

```text
R@1:  51.23
R@5:  85.28
R@10: 93.25
MRR:  66.22
```

The query-type breakdown is:

### Precise Queries

```text
R@1: 52.31
MRR: 67.73
```

### Fuzzy Queries

```text
R@1: 49.62
MRR: 63.98
```

The representation therefore performs strongly across both CRBench query categories.

---

# 11. Data-Aware Validation Experiments

DePlot table similarity was evaluated as a reranking signal over candidates retrieved by the Long-CLIP + Description semantic model.

Candidate depth and semantic/table weighting were selected using validation data rather than CRBench.

| Dataset | Semantic R@1 | Data-Aware R@1 | Change | Semantic MRR | Data-Aware MRR | Best Configuration |
|---|---:|---:|---:|---:|---:|---|
| ChartQA | 20.69 | **23.93** | **+3.24** | 28.56 | **31.97** | K=20, alpha=0.50 |
| Statista | 17.40 | **20.20** | **+2.80** | 25.38 | **28.46** | K=20, alpha=0.50 |
| Pew | **78.85** | 76.78 | **-2.07** | **85.07** | 83.97 | K=20, alpha=0.95 |

ChartQA and Statista independently selected the same configuration:

```text
Top-K = 20
semantic weight = 0.50
table weight = 0.50
```

---

# 12. ChartQA Validation

For ChartQA:

```text
Semantic baseline
R@1:  20.69
R@5:  36.05
R@10: 42.95
MRR:  28.56
```

After DePlot candidate reranking:

```text
R@1:  23.93
R@5:  40.13
R@10: 46.19
MRR:  31.97
```

Improvements:

```text
R@1:  +3.24
R@5:  +4.08
R@10: +3.24
MRR:  +3.41
```

This provides evidence that explicit table information can improve candidate discrimination.

---

# 13. Statista Validation

For Statista:

```text
Semantic baseline
R@1:  17.40
R@5:  32.55
R@10: 41.02
MRR:  25.38
```

After DePlot candidate reranking:

```text
R@1:  20.20
R@5:  36.90
R@10: 44.59
MRR:  28.46
```

Improvements:

```text
R@1:  +2.80
R@5:  +4.35
R@10: +3.57
MRR:  +3.08
```

Again, structured table evidence improves retrieval over the semantic baseline.

---

# 14. Pew Validation

Pew behaves very differently.

Semantic baseline:

```text
R@1:  78.85
R@5:  91.57
R@10: 95.27
MRR:  85.07
```

The best tested DePlot configuration obtains:

```text
R@1:  76.78
MRR:  83.97
```

with:

```text
Top-K = 20
semantic weight = 0.95
```

The high semantic weight indicates that the model should use almost no DePlot information for Pew.

This demonstrates that table evidence is not universally beneficial.

---

# 15. Query-Aware Gate Dataset

Because DePlot helps some queries but hurts others, a query-aware gate was trained to predict when table evidence should influence ranking.

Training examples were generated from Top-20 candidate sets.

For each validation query, multiple semantic/table weights were evaluated to determine whether any DePlot contribution improved the relevant chart's rank.

| Dataset | Examples | Queries Helped by DePlot |
|---|---:|---:|
| ChartQA | 957 | 19.54% |
| Statista | 4,851 | 22.72% |
| Pew | 676 | 6.36% |
| **Total** | **6,484** | — |

The majority of queries therefore prefer semantic-only retrieval.

Approximately one-fifth of ChartQA and Statista queries benefit from table evidence, while only a small fraction of Pew queries benefit.

---

# 16. Query-Aware Gate Features

The gate uses retrieval-time features including:

- semantic top score
- semantic top-1/top-2 margin
- semantic top-1/top-5 margin
- semantic score standard deviation
- table top score
- table top-1/top-2 margin
- table score standard deviation
- semantic/table top-result agreement
- table coverage

These features are designed to capture uncertainty in the semantic ranking and agreement or disagreement between semantic and structured-data evidence.

---

# 17. Cross-Source Gate Validation

A lightweight logistic-regression gate was trained using leave-one-source-out evaluation.

For each fold, one source dataset was excluded from training and used for evaluation.

| Held-Out Source | ROC-AUC |
|---|---:|
| ChartQA | 0.6758 |
| Statista | 0.5933 |
| Pew | 0.7713 |
| **Overall** | **0.6126** |

Cross-source retrieval performance changed from:

```text
Semantic baseline:
R@1: 24.29
MRR: 32.07
```

to:

```text
Query-aware gate:
R@1: 25.14
MRR: 33.61
```

Thus, the gate produced a modest improvement under held-out-source validation.

The final routing threshold was selected using this validation procedure before CRBench evaluation.

---

# 18. Final CRBench Query-Aware Gate Evaluation

Despite improving validation retrieval, the trained query-aware DePlot gate did **not** generalize successfully to CRBench.

| Method | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| **Long-CLIP + Description** | **51.23** | **85.28** | **93.25** | **66.22** |
| Long-CLIP + Description + Query-Aware DePlot Gate | 35.58 | 78.22 | 88.65 | 54.32 |
| Difference | **-15.65** | **-7.06** | **-4.60** | **-11.90** |

The trained gate therefore substantially degrades CRBench retrieval.

---

# 19. Gate Diagnostics

The gate selected DePlot reranking for:

```text
307 / 326 queries = 94.17%
```

Among those selected queries:

```text
Helped:     41
Hurt:      140
Unchanged: 126
```

The precision of selecting a genuinely helpful DePlot intervention was only:

```text
13.36%
```

The gate therefore strongly overestimates the usefulness of table evidence under the CRBench distribution.

---

# 20. Query-Type Analysis

The degradation occurs for both CRBench query categories.

| Query Type | Baseline R@1 | Gate R@1 | Baseline MRR | Gate MRR |
|---|---:|---:|---:|---:|
| Precise | **52.31** | 37.44 | **67.73** | 56.26 |
| Fuzzy | **49.62** | 32.82 | **63.98** | 51.43 |

Therefore, the failure cannot be attributed solely to fuzzy or ambiguous queries.

Instead, the learned routing behavior itself fails to transfer reliably to CRBench.

---

# 21. Ablation Summary

| Experiment | CRBench R@1 | Main Finding |
|---|---:|---|
| CLIP-B/16 | 10.70 | Weak full-corpus baseline |
| CLIP-B/16 + DePlot query gate | 4.90 | Global data fusion hurts retrieval |
| Long-CLIP-L | 41.10 | Stronger visual-semantic representation |
| Long-CLIP + DePlot query gate | 23.30 | Global table fusion again hurts |
| LCFT | 43.87 | Fine-tuning improves Long-CLIP R@1 |
| LCFT + selective DePlot | 42.02 | Selective reranking does not improve CRBench |
| Qwen Description + BGE | 49.69 | Strong textual-semantic representation |
| **Long-CLIP + Description** | **51.23** | Strongest semantic baseline in the current setup |
| Long-CLIP + Description + trained DePlot gate | 35.58 | Learned table routing fails under CRBench domain shift |

The experimental progression shows that stronger semantic representations generalize much better to CRBench than aggressive structured-data fusion.

At the same time, the positive ChartQA and Statista validation results demonstrate that DePlot information is not inherently unhelpful.

The central problem is deciding **when structured data evidence is sufficiently reliable and relevant to modify a strong semantic ranking**.

---

# 22. Main Research Finding

The experiments support the following conclusion:

> **Explicit structured chart data can improve retrieval, but its usefulness is strongly distribution-dependent. A retrieval system must not only extract numerical information from charts; it must also reliably estimate when that structured evidence should influence ranking.**

DePlot-based candidate reranking improves retrieval on ChartQA and Statista validation.

This demonstrates that explicit numerical and tabular information can provide useful evidence beyond visual-semantic and description representations.

However, the same behavior does not transfer reliably to CRBench.

A query-aware gate trained on ChartQA, Statista, and Pew improves held-out validation retrieval but activates table reranking far too aggressively under CRBench domain shift.

The result exposes **cross-domain calibration and routing of structured evidence** as a central challenge for data-aware chart retrieval.

---

# 23. Contributions

The experiments in this branch contribute:

1. A configurable CLIP/Long-CLIP query and chart-image retrieval pipeline.

2. Integration of DePlot/BGE structured table representations with visual-semantic retrieval.

3. Full-corpus CRBench evaluation against 21,862 charts.

4. Candidate-level data-aware reranking experiments.

5. Validation analysis demonstrating positive DePlot gains on ChartQA and Statista.

6. Analysis showing that Pew behaves differently and largely favors semantic-only retrieval.

7. Construction of a 6,484-query dataset for learning when structured table evidence is useful.

8. Training and cross-source evaluation of a query-aware data-routing gate.

9. Analysis of the gate's cross-domain failure on CRBench.

10. Identification of domain-robust structured-evidence routing as a key unresolved problem for data-aware chart retrieval.

The Long-CLIP + Description semantic combination is treated as a strong baseline and is not claimed as the novel contribution of the data-aware experiments.

---

# 24. Limitations

Several limitations remain.

## Domain Shift

The strongest limitation is the substantial distribution shift between ChartQA/Chart-to-Text validation data and CRBench.

The query-aware gate improves held-out validation retrieval but does not generalize to CRBench.

## Table Extraction Reliability

DePlot-derived tables may contain extraction errors.

The retrieval model currently has no explicit estimate of table extraction confidence.

## Routing Calibration

The learned gate substantially over-selects table reranking on CRBench.

Future models require stronger calibration or uncertainty estimation.

## Dataset Imbalance

The three gate-training datasets contain very different proportions of queries that benefit from DePlot.

For example:

```text
ChartQA:   19.54%
Statista:  22.72%
Pew:        6.36%
```

This makes domain-general routing difficult.

## Benchmark Usage

CRBench is treated as the final cross-domain benchmark. Hyperparameters for the final query-aware gate are selected using ChartQA, Statista, and Pew validation data rather than by optimizing against CRBench.

---

# 25. Future Work

Several directions follow directly from the experimental findings.

## Uncertainty-Aware Routing

Estimate confidence in both semantic retrieval and DePlot table extraction before allowing structured evidence to alter the ranking.

## Domain-Robust Calibration

Develop routing mechanisms that remain calibrated when query and chart distributions change.

## Learned Candidate Reranking

Instead of manually mixing semantic and table cosine similarities, train a candidate-level reranker using hard semantic candidates.

## Table Reliability Features

Use DePlot extraction quality, missing-value statistics, OCR confidence, or structural consistency as additional signals.

## Ranking-Preserving Fusion

Develop methods that preserve strong semantic rankings unless structured evidence provides sufficiently strong contradictory evidence.

## Domain Adaptation

Investigate whether small amounts of target-domain calibration data can improve routing without requiring full retraining.

---

# 26. Final Conclusion

The strongest CRBench result in the current experimental setup is obtained by combining Long-CLIP visual-semantic retrieval with Qwen/BGE chart-description retrieval.

The two-space semantic fusion achieves:

```text
Recall@1:  51.23
Recall@5:  85.28
Recall@10: 93.25
MRR:        66.22
```

The data-aware experiments provide a more nuanced result.

Explicit DePlot-derived table information improves retrieval on ChartQA and Statista validation, demonstrating that structured chart data can provide useful evidence beyond semantic similarity.

However, this improvement is not universal.

Pew strongly favors semantic retrieval, and a query-aware gate trained across ChartQA, Statista, and Pew does not transfer reliably to CRBench.

The final conclusion is therefore:

> **Structured data is valuable when it is relevant and trustworthy, but robust data-aware chart retrieval requires domain-general mechanisms for deciding when structured evidence should influence a strong semantic ranking.**

The main challenge is not simply extracting more information from charts. It is determining when each representation should be trusted.

---

# 27. Reproducibility

The repository contains:

- preprocessing code
- embedding interfaces
- training code
- evaluation scripts
- query-aware fusion experiments
- candidate-reranking experiments
- validation scripts
- compact experimental summaries

Large generated artifacts are intentionally excluded from Git.

These include:

```text
cache/
data/raw/
large embedding arrays (*.npy)
trained checkpoints (*.pt)
serialized gate models (*.pkl)
downloaded archives (*.zip, *.tgz)
large per-query result files
```

The experiments can be reproduced when the corresponding datasets and pretrained/cached representations are available.

The principal cached representations used by the final experiments are:

```text
lc_image.npy
lc_query.npy

desc.npy
query.npy

table.npy
```

with corresponding ID files used to align queries and charts across representations.

---

# 28. Repository Artifact Policy

This repository contains the implementation and experiment configuration but does not include downloaded datasets, generated embedding caches, large per-query outputs, or trained model checkpoints.

Compact result summaries may be retained to document the experimental findings without storing large generated artifacts.
