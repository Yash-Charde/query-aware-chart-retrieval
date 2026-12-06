## CLIP-B/16 Data-Aware Chart Retrieval

This branch extends the query-aware chart retrieval framework with **CLIP ViT-B/16** as the visual-semantic representation. The experiment investigates whether combining CLIP representations with structured chart data improves chart retrieval compared with zero-shot CLIP retrieval.

### Architecture

The implementation uses three frozen representations:

- **Query representation:** CLIP ViT-B/16 text embedding — 512 dimensions
- **Semantic chart representation:** CLIP ViT-B/16 image embedding — 512 dimensions
- **Structured chart representation:** BGE embedding of the dataset-provided gold table — 768 dimensions

Because the representations have different dimensionalities, separate trainable projection heads map them into a common 512-dimensional retrieval space.

The final score is:

\[
S(q,c)
=
\alpha(q)
\left[
a_1 \cos(z_q,z_{sem}) + b_1
\right]
+
(1-\alpha(q))
\left[
a_2 \cos(z_q,z_{tab}) + b_2
\right]
\]

where:

- \(z_q\) is the projected CLIP query representation,
- \(z_{sem}\) is the projected CLIP chart-image representation,
- \(z_{tab}\) is the projected BGE table representation,
- \(\alpha(q)\) is the semantic-branch weight produced by the query-aware gate.

For the query-aware model:

\[
\alpha(q)=\sigma(\mathrm{MLP}(h_q))
\]

CLIP and BGE remain frozen. Training updates only the projection heads, fusion gate, branch calibration parameters, and contrastive temperature.

---

### Datasets

The experiment uses the complete official train/validation/test splits of:

| Dataset | Charts | Queries |
|---|---:|---:|
| ChartQA | 17,141 | 23,111 |
| Chart-to-Text Statista | 34,811 | 32,501 |
| Chart-to-Text Pew | 9,285 | 7,309 |
| **Total** | **61,237** | **62,921** |

The model is trained jointly on the training splits of ChartQA, Statista, and Pew. Validation splits are used for checkpoint selection, and all reported final results use held-out test splits.

---

### Configuration

The original pipeline remains available through:

```text
configs/default.yaml
```

The CLIP-B/16 experiment uses:

```text
configs/clip_b16.yaml
```

The primary representation configuration is:

```yaml
semantic_field: clip_image
query_embedding_field: clip_query
table_field: gold_table
```

Additional ablation configurations include:

```text
configs/table_only.yaml
configs/fixed.yaml
configs/global.yaml
```

---

### Generate CLIP Embeddings

Generate both image and query embeddings for each source:

```bash
python -m qacr.encode.clip --source chartqa --mode all
python -m qacr.encode.clip --source c2t_statista --mode all
python -m qacr.encode.clip --source c2t_pew --mode all
```

This produces:

```text
CLIP image embedding: 512-D
CLIP query embedding: 512-D
```

---

### Generate Gold-Table BGE Embeddings

```bash
python -m qacr.encode.bge --source chartqa --fields gold_table
python -m qacr.encode.bge --source c2t_statista --fields gold_table
python -m qacr.encode.bge --source c2t_pew --fields gold_table
```

The resulting structured representation is:

```text
BGE gold-table embedding: 768-D
```

---

### Training

The final model is trained for 10 epochs with:

```text
Batch size:             256
Learning rate:          5e-4
Weight decay:           0.01
Warmup fraction:        0.05
Auxiliary loss weight:  0.5
Random seed:            42
```

Hard-negative mining starts after epoch 0:

```text
Hard negatives/query: 2
Rank range:           3–50
```

Train the query-aware CLIP model with:

```bash
python -m qacr.train --config configs/clip_b16.yaml
```

On ASU Sol, the provided Slurm scripts can be used for GPU training.

---

## Results

### ChartQA Test Set

1,250 test queries over 987 candidate charts.

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Mean α |
|---|---:|---:|---:|---:|---:|---:|
| CLIP-B/16 zero-shot | 8.0 | 13.2 | 16.6 | 11.1 | 11.7 | — |
| Fixed 50/50 | 56.2 | 88.7 | 94.2 | 70.3 | 75.9 | 0.50 |
| Global gate | 58.2 | **89.5** | **94.9** | 71.7 | 77.2 | 0.41 |
| Table-only | **59.3** | 88.7 | 94.0 | **72.1** | 77.2 | 0.00 |
| Query-aware gate | 58.5 | 89.2 | 94.8 | 72.0 | **77.4** | 0.13 |

The structured representation accounts for most of the improvement over zero-shot CLIP. The query-aware model produces the highest nDCG@10, while table-only produces the highest R@1 and MRR on ChartQA.

---

### Cross-Dataset Test Results

#### Recall@1

| Model | ChartQA | Statista | Pew |
|---|---:|---:|---:|
| CLIP-B/16 zero-shot | 8.0 | 4.5 | 62.1 |
| Table-only | **59.3** | 42.2 | 85.4 |
| Query-aware | 58.5 | **44.0** | **86.2** |

#### Full Comparison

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

### Main Findings

**1. Structured chart data substantially improves retrieval.**

The query-aware system improves Recall@1 over zero-shot CLIP from:

- **8.0% → 58.5%** on ChartQA
- **4.5% → 44.0%** on Statista
- **62.1% → 86.2%** on Pew

This indicates that visual-semantic similarity alone is insufficient for many chart-retrieval queries and that explicit structured information provides a strong retrieval signal.

**2. The structured branch is the dominant signal.**

The learned query-aware gate assigns average semantic weights of approximately:

```text
ChartQA:  α = 0.13
Statista: α = 0.13
Pew:      α = 0.16
```

Thus, approximately 84–87% of the average fusion weight is assigned to the structured-data branch.

**3. CLIP remains complementary.**

Although the table-only model is slightly stronger on ChartQA R@1 and MRR, query-aware fusion improves all reported metrics over table-only on Statista and Pew.

On ChartQA, query-aware fusion also improves R@5, R@10, and nDCG@10 relative to table-only.

**4. Equal fusion is not optimal.**

The fixed 50/50 model underperforms learned weighting on the ChartQA test set, indicating that semantic and structured representations should not necessarily receive equal weight.

---

## Important Limitation: Gold Tables

The structured branch in this experiment uses **dataset-provided gold tables**, not tables automatically extracted from chart images.

Gold tables were used to isolate the contribution of structured chart information from table-extraction errors.

Therefore, these results should be interpreted as a **gold-table / oracle structured-data setting** rather than as the performance of a fully image-only retrieval pipeline.

An end-to-end system would require:

```text
Chart image
    ↓
Table extractor (e.g. DePlot)
    ↓
Predicted table
    ↓
BGE embedding
    ↓
Data-aware retrieval
```

Errors introduced during automatic table extraction may reduce retrieval performance.

Evaluating the difference between gold-table and automatically extracted-table retrieval is an important direction for future work.

---

## Testing

Run the repository test suite with:

```bash
pytest -q
```

The default configuration remains compatible with the original pipeline and synthetic end-to-end tests. CLIP-specific experiments should explicitly use `configs/clip_b16.yaml`.

---

## Summary

This branch demonstrates that combining **CLIP ViT-B/16 visual-semantic representations with structured chart data** substantially improves chart retrieval across ChartQA, Statista, and Pew.

The experiments show that structured information provides the majority of the retrieval signal, while CLIP contributes complementary visual-semantic information. Query-aware fusion provides additional gains on several datasets and ranking metrics by adapting the relative contribution of the two representations to the query.
