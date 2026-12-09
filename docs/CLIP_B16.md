# Query-Aware Data-Aware Chart Retrieval with CLIP-B/16

This branch extends the query-aware chart retrieval framework with **CLIP ViT-B/16** as the visual-semantic representation.

The goal of the experiment is to investigate whether combining visual-semantic CLIP representations with **structured chart data** improves chart retrieval compared with zero-shot CLIP retrieval.

The final system combines:

- CLIP ViT-B/16 text embeddings for queries
- CLIP ViT-B/16 image embeddings for charts
- BGE embeddings of structured chart tables
- Trainable projection heads
- Query-aware fusion
- Hard-negative mining

CLIP and BGE remain frozen during retrieval-model training.

---

## Architecture

The system uses three representations:

- **Query representation:** CLIP ViT-B/16 text embedding — 512 dimensions
- **Semantic chart representation:** CLIP ViT-B/16 image embedding — 512 dimensions
- **Structured chart representation:** BGE embedding of the dataset-provided gold table — 768 dimensions

Because these representations have different dimensionalities, separate trainable projection heads map them into a common **512-dimensional retrieval space**.

### Retrieval Pipeline

```text
                         Query
                           |
                           v
                  CLIP-B/16 Text
                        512-D
                           |
                           v
                  Query Projection
                           |
                         512-D
                           |
             +-------------+-------------+
             |                           |
             |                           |
      Semantic Branch              Data Branch
             |                           |
        Chart Image                  Gold Table
             |                           |
             v                           v
       CLIP-B/16 Image               BGE Encoder
           512-D                       768-D
             |                           |
             v                           v
     Semantic Projection          Table Projection
             |                           |
           512-D                       512-D
             |                           |
             v                           v
      cosine(q, image)             cosine(q, table)
             |                           |
             +-------------+-------------+
                           |
                    Query-Aware Gate
                           |
                  alpha(q), 1-alpha(q)
                           |
                           v
                      Fused Score
                           |
                           v
                     Chart Ranking
```

### Retrieval Score

The final retrieval score is:

$$
S(q,c) =
\alpha(q)\left[a_1\cos(z_q,z_{\mathrm{sem}})+b_1\right]
+
(1-\alpha(q))
\left[a_2\cos(z_q,z_{\mathrm{tab}})+b_2\right]
$$

where:

- $z_q$ is the projected CLIP query representation,
- $z_{\mathrm{sem}}$ is the projected CLIP chart-image representation,
- $z_{\mathrm{tab}}$ is the projected BGE table representation,
- $\alpha(q)$ is the semantic-branch weight.

For the query-aware model:

$$
\alpha(q)=\sigma\left(\mathrm{MLP}(h_q)\right)
$$

The table weight is therefore:

$$
\beta(q)=1-\alpha(q)
$$

CLIP and BGE remain frozen. Training updates the projection heads, fusion gate, branch-calibration parameters, and contrastive temperature.

---

## Datasets

The experiment uses the official train, validation, and test splits from three chart datasets.

| Dataset | Charts | Queries |
|---|---:|---:|
| ChartQA | 17,141 | 23,111 |
| Chart-to-Text Statista | 34,811 | 32,501 |
| Chart-to-Text Pew | 9,285 | 7,309 |
| **Total** | **61,237** | **62,921** |

### ChartQA

| Split | Charts | Queries |
|---|---:|---:|
| Train | 15,474 | 20,901 |
| Validation | 680 | 960 |
| Test | 987 | 1,250 |

### Chart-to-Text Statista

| Split | Charts | Queries |
|---|---:|---:|
| Train | 24,368 | 22,741 |
| Validation | 5,221 | 4,878 |
| Test | 5,222 | 4,882 |

### Chart-to-Text Pew

| Split | Charts | Queries |
|---|---:|---:|
| Train | 6,500 | 5,130 |
| Validation | 1,392 | 1,099 |
| Test | 1,393 | 1,080 |

The retrieval model is jointly trained using the training splits of all three datasets.

Validation splits are used for model selection. Final reported results use the held-out test splits.

---

## Configuration

The repository retains the original generic configuration:

```text
configs/default.yaml
```

The CLIP-B/16 experiment uses:

```text
configs/clip_b16.yaml
```

The primary CLIP configuration uses:

```yaml
semantic_field: clip_image
query_embedding_field: clip_query
table_field: gold_table
```

This corresponds to:

```text
Query       -> CLIP text  -> 512-D
Chart image -> CLIP image -> 512-D
Gold table  -> BGE        -> 768-D
```

Additional ablation configurations include:

```text
configs/table_only.yaml
configs/fixed.yaml
configs/global.yaml
```

---

## Installation

Create the project environment and install the package according to the repository setup instructions.

Verify the installation with:

```bash
pytest -q
```

The repository test suite should pass using `configs/default.yaml`.

CLIP-specific experiments should explicitly use:

```text
configs/clip_b16.yaml
```

---

## Data Preparation

Prepare the datasets before generating embeddings.

The experiments use:

```text
ChartQA
Chart-to-Text Statista
Chart-to-Text Pew
```

Generated datasets, embedding caches, checkpoints, and logs are intentionally excluded from Git because of their size.

---

## Generate CLIP Embeddings

Generate CLIP-B/16 image and query embeddings for ChartQA:

```bash
python -m qacr.encode.clip --source chartqa --mode all
```

Generate Statista embeddings:

```bash
python -m qacr.encode.clip --source c2t_statista --mode all
```

Generate Pew embeddings:

```bash
python -m qacr.encode.clip --source c2t_pew --mode all
```

The resulting representations have dimensions:

```text
CLIP image embedding: 512-D
CLIP query embedding: 512-D
```

---

## Generate Structured Table Embeddings

The structured branch uses BGE embeddings of dataset-provided gold tables.

ChartQA:

```bash
python -m qacr.encode.bge --source chartqa --fields gold_table
```

Statista:

```bash
python -m qacr.encode.bge --source c2t_statista --fields gold_table
```

Pew:

```bash
python -m qacr.encode.bge --source c2t_pew --fields gold_table
```

The resulting representation is:

```text
Gold table -> BGE -> 768-D
```

---

## Training

The final model is trained jointly on:

```text
ChartQA
+ Statista
+ Pew
```

### Training Hyperparameters

| Parameter | Value |
|---|---:|
| Epochs | 10 |
| Batch size | 256 |
| Learning rate | 5e-4 |
| Weight decay | 0.01 |
| Warmup fraction | 0.05 |
| Auxiliary loss weight | 0.5 |
| Random seed | 42 |

Hard-negative mining begins after epoch 0.

| Hard-negative parameter | Value |
|---|---:|
| Start epoch | 1 |
| Negatives per query | 2 |
| Minimum rank | 3 |
| Maximum rank | 50 |

Train the query-aware CLIP model with:

```bash
python -m qacr.train --config configs/clip_b16.yaml
```

On ASU Sol, the provided Slurm scripts can be used to request an A100 GPU and run training as a batch job.

---

# Experimental Results

Evaluation uses:

- Recall@1
- Recall@5
- Recall@10
- Mean Reciprocal Rank (MRR)
- nDCG@10

---

## ChartQA Test Results

Evaluation uses **1,250 test queries over 987 candidate charts**.

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Mean alpha |
|---|---:|---:|---:|---:|---:|---:|
| CLIP-B/16 zero-shot | 8.0 | 13.2 | 16.6 | 11.1 | 11.7 | — |
| Fixed 50/50 | 56.2 | 88.7 | 94.2 | 70.3 | 75.9 | 0.50 |
| Global gate | 58.2 | **89.5** | **94.9** | 71.7 | 77.2 | 0.41 |
| Table-only | **59.3** | 88.7 | 94.0 | **72.1** | 77.2 | 0.00 |
| Query-aware gate | 58.5 | 89.2 | 94.8 | 72.0 | **77.4** | 0.13 |

### Improvement over Zero-Shot CLIP

For the query-aware model:

| Metric | CLIP | Query-aware | Absolute improvement |
|---|---:|---:|---:|
| R@1 | 8.0 | 58.5 | +50.5 pp |
| R@5 | 13.2 | 89.2 | +76.0 pp |
| R@10 | 16.6 | 94.8 | +78.2 pp |
| MRR | 11.1 | 72.0 | +60.9 pp |
| nDCG@10 | 11.7 | 77.4 | +65.7 pp |

The table-only model obtains the highest R@1 and MRR on ChartQA, while the query-aware model obtains the highest nDCG@10.

---

## Statista Test Results

Evaluation uses **4,882 test queries over 5,222 candidate charts**.

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Mean alpha |
|---|---:|---:|---:|---:|---:|---:|
| CLIP-B/16 zero-shot | 4.5 | 9.5 | 13.1 | 7.3 | 8.2 | — |
| Table-only | 42.2 | 72.6 | 82.4 | 55.9 | 61.7 | 0.00 |
| Query-aware | **44.0** | **73.7** | **83.3** | **57.3** | **63.1** | 0.13 |

The query-aware model outperforms table-only across all reported Statista metrics.

Recall@1 improves from:

$$
4.5\% \rightarrow 44.0\%
$$

an absolute improvement of **39.5 percentage points** over zero-shot CLIP.

---

## Pew Test Results

Evaluation uses **1,080 test queries over 1,393 candidate charts**.

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Mean alpha |
|---|---:|---:|---:|---:|---:|---:|
| CLIP-B/16 zero-shot | 62.1 | 76.7 | 80.6 | 68.8 | 71.4 | — |
| Table-only | 85.4 | 96.9 | 98.2 | 90.7 | 92.5 | 0.00 |
| Query-aware | **86.2** | **97.2** | **98.4** | **91.3** | **93.0** | 0.16 |

Pew differs from ChartQA and Statista because zero-shot CLIP already performs strongly.

Nevertheless, adding structured data improves Recall@1 from:

$$
62.1\% \rightarrow 86.2\%
$$

an absolute improvement of **24.1 percentage points**.

---

# Cross-Dataset Comparison

## Recall@1

| Model | ChartQA | Statista | Pew |
|---|---:|---:|---:|
| CLIP-B/16 zero-shot | 8.0 | 4.5 | 62.1 |
| Table-only | **59.3** | 42.2 | 85.4 |
| Query-aware | 58.5 | **44.0** | **86.2** |

---

## Full Cross-Dataset Results

| Dataset / Model | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| ChartQA — CLIP | 8.0 | 13.2 | 16.6 | 11.1 | 11.7 |
| ChartQA — Table-only | **59.3** | 88.7 | 94.0 | **72.1** | 77.2 |
| ChartQA — Query-aware | 58.5 | **89.2** | **94.8** | 72.0 | **77.4** |
| Statista — CLIP | 4.5 | 9.5 | 13.1 | 7.3 | 8.2 |
| Statista — Table-only | 42.2 | 72.6 | 82.4 | 55.9 | 61.7 |
| Statista — Query-aware | **44.0** | **73.7** | **83.3** | **57.3** | **63.1** |
| Pew — CLIP | 62.1 | 76.7 | 80.6 | 68.8 | 71.4 |
| Pew — Table-only | 85.4 | 96.9 | 98.2 | 90.7 | 92.5 |
| Pew — Query-aware | **86.2** | **97.2** | **98.4** | **91.3** | **93.0** |

---

# Ablation Study

Four fusion strategies were compared with the CLIP baseline.

### Table-only

$$
\alpha = 0
$$

Only the structured table branch contributes to the final score.

### Fixed Fusion

$$
\alpha = 0.5
$$

CLIP and structured representations receive equal weight.

### Global Gate

A single learned value of $\alpha$ is shared by every query.

The final ChartQA global model learned approximately:

$$
\alpha = 0.41
$$

### Query-Aware Gate

The fusion weight depends on the individual query:

$$
\alpha(q)=\sigma\left(\mathrm{MLP}(h_q)\right)
$$

The mean semantic weights observed on the test datasets were:

| Dataset | Mean alpha |
|---|---:|
| ChartQA | 0.13 |
| Statista | 0.13 |
| Pew | 0.16 |

These values indicate that the learned model places most of its weight on the structured-data branch.

---

# Main Findings

## 1. Structured chart data substantially improves retrieval

The largest and most consistent result is the improvement obtained by introducing explicit structured chart information.

Query-aware Recall@1 improves over zero-shot CLIP by:

```text
ChartQA:   8.0 -> 58.5   (+50.5 pp)
Statista:  4.5 -> 44.0   (+39.5 pp)
Pew:      62.1 -> 86.2   (+24.1 pp)
```

The benefit is therefore observed across all three evaluated datasets.

---

## 2. The structured branch provides the majority of the retrieval signal

The query-aware model learns low semantic weights:

```text
ChartQA:   alpha = 0.13
Statista:  alpha = 0.13
Pew:       alpha = 0.16
```

This means that, on average, approximately **84–87% of the fusion weight is assigned to the structured-data branch**.

---

## 3. CLIP provides complementary information

The table-only model is already substantially stronger than zero-shot CLIP.

However, query-aware fusion improves over table-only across all reported metrics on Statista and Pew.

On ChartQA, table-only obtains slightly higher R@1 and MRR, while query-aware fusion obtains higher R@5, R@10, and nDCG@10.

Therefore, the experiments suggest that CLIP contributes complementary visual-semantic information, although structured chart data remains the dominant retrieval signal.

---

## 4. Equal weighting is not optimal

The fixed 50/50 model achieves:

```text
ChartQA R@1: 56.2
ChartQA MRR: 70.3
```

Both learned weighting approaches perform better on these metrics.

This suggests that visual and structured representations should not automatically receive equal weight.

---

# Important Limitation: Gold Tables

The structured branch in these experiments uses **dataset-provided gold tables** rather than tables automatically extracted from chart images.

The experimental pipeline is therefore:

```text
Dataset Gold Table
       |
       v
      BGE
       |
       v
Structured Representation
       |
       v
Data-Aware Retrieval
```

rather than:

```text
Chart Image
     |
     v
Automatic Table Extractor
     |
     v
Predicted Table
     |
     v
BGE
     |
     v
Data-Aware Retrieval
```

Gold tables were intentionally used to isolate the contribution of structured chart information from table-extraction errors.

Therefore, the reported results should be interpreted as a **gold-table / oracle structured-data setting**.

They do not represent the performance of a fully image-only end-to-end system.

A production system would require an automatic table extractor such as DePlot. Extraction errors could reduce retrieval performance.

A natural future experiment is therefore to compare:

```text
Gold-table retrieval
        vs.
Automatically extracted-table retrieval
```

to quantify the effect of table-extraction quality.

---

# Testing

Run the complete test suite with:

```bash
pytest -q
```

The original/default pipeline uses:

```text
configs/default.yaml
```

CLIP-specific experiments use:

```text
configs/clip_b16.yaml
```

Keeping these configurations separate preserves compatibility with the repository's original synthetic end-to-end tests.

---

# Repository Notes

Large machine-specific/generated artifacts are excluded from Git, including:

```text
data/raw/
data/processed/
cache/
runs/
results/
logs/
```

This repository therefore contains the implementation and experiment configuration but does not include downloaded datasets, generated embedding caches, or trained model checkpoints.

---

# Conclusion

This experiment demonstrates that combining **CLIP ViT-B/16 visual-semantic representations with structured chart data** can substantially improve chart retrieval.

Across ChartQA, Statista, and Pew, the data-aware models substantially outperform zero-shot CLIP.

The ablation experiments show that structured information provides the majority of the retrieval signal. At the same time, query-aware fusion demonstrates that CLIP can provide complementary information, producing improvements over table-only retrieval on Statista and Pew and improvements in deeper-ranking metrics on ChartQA.

Overall, the results support a data-aware retrieval architecture in which visual-semantic and structured chart representations are jointly modeled rather than relying exclusively on visual similarity.
