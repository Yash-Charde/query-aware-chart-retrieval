# Final Experiment: Frozen SigLIP2-Large-384 + BGE Description Fusion

## Reported experiment scope

This is the final SigLIP2 experiment reported for the project. It evaluates a frozen `google/siglip2-large-patch16-384` model and its fixed 50/50 fusion with BGE embeddings of Qwen-generated chart descriptions.

The reported result does **not** use:

- model fine-tuning;
- learned retrieval heads or query gates;
- V2 or V3 experiments;
- counterfactual or synthetic triplet training;
- ChartQAPro;
- CRBench training or hyperparameter tuning.

CRBench is used only for final evaluation.

This branch is built on the shared November codebase; the newer retrieval pipeline is maintained on `main`.

## Method

The experiment has two retrieval methods.

### 1. Frozen SigLIP2-Large-384 image retrieval

- The query is encoded using the frozen SigLIP2 text tower.
- The complete chart image is resized to 384 × 384 by the Hugging Face processor.
- The chart is encoded using the frozen SigLIP2 vision tower.
- Retrieval uses cosine similarity between L2-normalized 1024-dimensional vectors.

The evaluation name is:

```text
zs_siglip2l
```

### 2. SigLIP2 image + BGE/Qwen description fusion

The second method combines:

1. SigLIP2 query-to-chart-image similarity.
2. BGE query-to-Qwen-description similarity.

For each query, both score vectors are independently z-score normalized and combined with fixed equal weights:

```text
0.5 × normalized SigLIP2 image score
+ 0.5 × normalized BGE description score
```

The evaluation name is:

```text
zs_siglip2l_desc
```

No fusion weight is learned on CRBench.

## Implementation files

```text
src/qacr/encode/siglip2.py
configs/default.yaml
scripts/sol_siglip2_job.sbatch
README_SIGLIP2.md
```

The shared evaluation implementation loads the named `siglip2l_query` and `siglip2l_image` vectors while preserving the original BGE `query` and `desc` vectors.

## Configuration

```yaml
siglip2:
  model: google/siglip2-large-patch16-384
  name: siglip2l
  batch_size: 8
  max_length: 64
  fusion_weight: 0.5
```

## Existing BGE description view

This experiment reuses the existing BGE query vectors and BGE embeddings of Qwen-generated chart descriptions:

```text
cache/crbench/emb/query.npy
cache/crbench/emb/query.ids.json
cache/crbench/emb/desc.npy
cache/crbench/emb/desc.ids.json
```

SigLIP2 uses model-specific filenames in the same cache directory, so it does not overwrite these BGE vectors.

### Optional cache override for shared Sol installations

The default commands use the repository `cache/` directory. If it points to another user's read-only scratch space, use the optional override `--set paths.cache=/scratch/$USER/siglip2-fusion-cache`. Before evaluation, the copied BGE query and description vectors must go inside the override's crbench/emb/ subfolder, not directly in the override root. For the Sol override above, run:

    mkdir -p /scratch/$USER/siglip2-fusion-cache/crbench/emb && cp cache/crbench/emb/{query,desc}.* /scratch/$USER/siglip2-fusion-cache/crbench/emb/

This override is not required for a normal repository clone.

## Generate SigLIP2 embeddings

Run interactively on a GPU:

```bash
python -m qacr.encode.siglip2 \
  --source crbench \
  --fields query siglip2_image \
  --skip-excluded \
  --set \
  siglip2.model=google/siglip2-large-patch16-384 \
  siglip2.name=siglip2l \
  siglip2.batch_size=8
```

Alternatively, submit the included Sol job from the repository root:

```bash
mkdir -p logs/siglip2
sbatch scripts/sol_siglip2_job.sbatch
```

Expected named outputs:

```text
cache/crbench/emb/siglip2l_query.npy
cache/crbench/emb/siglip2l_query.ids.json
cache/crbench/emb/siglip2l_image.npy
cache/crbench/emb/siglip2l_image.ids.json
```

The existing BGE vectors remain:

```text
cache/crbench/emb/query.npy
cache/crbench/emb/query.ids.json
cache/crbench/emb/desc.npy
cache/crbench/emb/desc.ids.json
```

## CRBench evaluation

```bash
python -m qacr.evaluate.run \
  --source crbench \
  --methods zs_desc zs_siglip2l zs_siglip2l_desc \
  --name siglip2_large384_desc_fusion
```

Evaluation uses all 326 CRBench queries and 21,862 candidate charts.

## Final results

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen SigLIP2-Large-384 image (`zs_siglip2l`) | 50.0 | 77.0 | 87.4 | 62.4 | 67.9 | 82.2 |
| **SigLIP2-Large-384 + BGE/Qwen description, 50/50 (`zs_siglip2l_desc`)** | **60.1** | **90.5** | **96.0** | **73.0** | **78.5** | **86.2** |

`Group top-1` measures how often the correct chart ranks first within its look-alike group. Random chance is 20%.

## Precise/fuzzy breakdown

| Query kind | N | R@1 | R@5 | R@10 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| Fuzzy | 131 | 54.2 | 87.8 | 95.4 | 67.8 | 74.3 |
| Precise | 195 | 64.1 | 92.3 | 96.4 | 76.5 | 81.2 |

## Significance test

The fused method was compared against the BGE/Qwen description match:

```bash
python -m qacr.evaluate.significance \
  results/siglip2_large384_desc_fusion/per_query/zs_siglip2l_desc.jsonl \
  results/siglip2_large384_desc_fusion/per_query/zs_desc.jsonl \
  --metric ndcg@10
```

Result over all 326 queries:

```text
Mean nDCG@10 difference: +0.0921
95% confidence interval: [0.0658, 0.1196]
One-sided paired-bootstrap p-value: < 0.0001
```

The fixed fusion therefore improves nDCG@10 by 9.21 percentage points over description-only retrieval, and the improvement is statistically significant.

## Reproducibility notes

- SigLIP2-Large-384 is frozen and used as downloaded.
- The whole chart is resized to 384 × 384.
- SigLIP2 queries use natural query text without the BGE instruction.
- BGE query and Qwen-description embeddings use the existing project preprocessing.
- Embeddings are saved as float16 and loaded as float32.
- All retrieval vectors are L2-normalized.
- No CRBench example is used for training, validation, or weight selection.
- Generated embeddings, datasets, caches, and checkpoints remain under `/scratch` and are not committed to Git.
