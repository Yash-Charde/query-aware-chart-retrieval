# SigLIP2 for Query-Aware Chart Retrieval

This document describes the controlled SigLIP2 experiment added on the `parneet` branch of the `query-aware-chart-retrieval` project. The objective was to compare a recent vision-language encoder with the existing retrieval pipeline while preserving the same datasets, splits, evaluation code, and CRBench test set.

## Experiment summary

- **Model:** `google/siglip2-base-patch16-224`
- **Model use:** frozen, zero-shot image-text retrieval
- **Training sources for the optional retrieval head:** ChartQA, Chart-to-Text Statista, and Chart-to-Text Pew
- **Evaluation dataset:** CRBench test split
- **Evaluation corpus:** 21,862 charts
- **Evaluation queries:** 326
- **Embedding dimension:** 768
- **Image resolution:** 224 × 224, handled by the Hugging Face processor
- **Text maximum length:** 64 tokens
- **Similarity:** cosine similarity between L2-normalized embeddings
- **Primary metrics:** Recall@1/5/10, MRR, nDCG@10, and group top-1

The existing normalized datasets, deduplication results, train/validation/test splits, excluded-chart list, DePlot outputs, and evaluation implementation were reused. This keeps the SigLIP2 result directly comparable with the other encoder experiments in the project.

## Implementation

The SigLIP2 integration adds the following files or configuration:

- `src/qacr/encode/siglip2.py` — encodes natural-language queries with the SigLIP2 text tower and chart images with the SigLIP2 vision tower.
- `scripts/sol_siglip2_job.sbatch` — Sol GPU job for producing SigLIP2 embeddings.
- `configs/default.yaml` — contains the SigLIP2 model, batch size, and maximum text length.

Configuration:

```yaml
siglip2:
  model: google/siglip2-base-patch16-224
  batch_size: 32
  max_length: 64
```

No BGE query instruction is added to SigLIP2 queries. SigLIP2 is trained for direct text-image alignment, so queries are passed as natural text.

### Field compatibility

For compatibility with the existing evaluation pipeline, the direct SigLIP2 chart-image embedding is stored in the `desc` embedding field. Therefore, `zs_desc` in the result table means **direct SigLIP2 query-to-image retrieval**, not retrieval over a generated textual description.

## Data reuse

The experiment reused the project data already prepared on Sol:

- `data/processed/<source>/charts.jsonl`
- `data/processed/<source>/queries.jsonl`
- `data/processed/excluded_charts.txt`
- chart images under `data/raw`
- existing DePlot and metadata caches for secondary branches

The controlled training configuration retained the original sources:

```yaml
sources:
  train: [chartqa, c2t_statista, c2t_pew]
  eval: crbench
```

The optional Yash-style retrieval-head training used 46,435 training queries over 43,320 charts and 6,484 validation queries over 6,682 charts. It ran for the existing default of 10 epochs. The best CRBench result, however, came from frozen zero-shot SigLIP2 image-text similarity and does not depend on the learned query gate.

## Environment setup on Sol

```bash
cd /scratch/$USER/query-aware-chart-retrieval
source scripts/sol_env.sh
export HF_HOME=/scratch/$USER/hf-cache
```

Confirm that the allocated node has a GPU:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

## Generate SigLIP2 embeddings

Create a separate cache so the original project embeddings are not overwritten:

```bash
mkdir -p /scratch/$USER/siglip2-cache
```

Encode CRBench queries and chart images:

```bash
python -m qacr.encode.siglip2 \
  --source crbench \
  --fields query desc \
  --skip-excluded \
  --set \
  paths.cache=/scratch/$USER/siglip2-cache
```

Expected outputs:

```text
/scratch/$USER/siglip2-cache/crbench/emb/query.npy
/scratch/$USER/siglip2-cache/crbench/emb/query.ids.json
/scratch/$USER/siglip2-cache/crbench/emb/desc.npy
/scratch/$USER/siglip2-cache/crbench/emb/desc.ids.json
```

The completed CRBench encoding contains 326 query vectors and 21,862 chart-image vectors, each with dimension 768.

## Optional retrieval-head training

To reproduce the original pipeline's learned retrieval heads with SigLIP2 embeddings:

```bash
python -m qacr.train \
  --set \
  paths.cache=/scratch/$USER/siglip2-cache \
  paths.runs=runs/siglip2 \
  model.gate=query_gate \
  train.run_name=query_gate
```

This uses the existing 10-epoch training configuration and saves the best validation checkpoint to:

```text
runs/siglip2/query_gate/best.pt
```

## CRBench evaluation

```bash
python -m qacr.evaluate.run \
  --source crbench \
  --split test \
  --checkpoints runs/siglip2/query_gate/best.pt \
  --set \
  paths.cache=/scratch/$USER/siglip2-cache \
  paths.results=results/siglip2_crbench
```

## Best controlled result

The best SigLIP2 method was frozen zero-shot query-to-chart image retrieval (`zs_desc`):

| Method | Recall@1 | Recall@5 | Recall@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen SigLIP2 image-text (`zs_desc`) | **27.0** | **52.8** | **62.6** | **39.1** | **43.9** | **72.1** |

`group top-1` measures how often the correct chart ranks first within its five-chart look-alike group. Random chance is 20%.

## Findings

1. Frozen SigLIP2 provides a strong direct query-to-chart retrieval baseline without chart-specific backbone training.
2. The 72.1% group top-1 score shows that SigLIP2 frequently distinguishes the correct chart among visually similar candidates.
3. Direct SigLIP2 image-text retrieval outperformed the learned semantic-only and query-gated variants in this experiment.
4. Chart-specific full-backbone and projection-only V3 tuning did not improve the held-out CRBench result. The frozen SigLIP2 result is therefore retained as the primary controlled result.
5. These results support keeping the frozen encoder as the fair comparison against CLIP-B/16 and the existing Qwen/DePlot/BGE pipeline.

## Reproducibility notes

- CRBench is used only for final evaluation and is not included in training.
- The same 326 CRBench queries and 21,862-chart corpus are used across methods.
- Embeddings are saved as float16 and loaded as float32 by the existing I/O utilities.
- All embeddings are L2-normalized before cosine-similarity retrieval.
- Large datasets, Hugging Face model files, generated embeddings, checkpoints, and result caches should remain under `/scratch` and should not be committed to Git.


