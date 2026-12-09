# Fine-tuning ChartFinder's model (Long-CLIP-L) and query-aware fusion

ChartFinder, the published CRBench benchmark, is Long-CLIP-L (ViT-L/14 image encoder, 248-token text
encoder) fine-tuned contrastively on charts paired with LLM-written insights (lr 1e-6, 20 epochs,
batch 256, images resized whole instead of center-cropped). This guide fine-tunes the same model on our
training charts, with hard negatives as an on/off switch, and then combines it per query with our
description view (the query-aware part).

Run everything from `/scratch/$USER/query-aware-chart-retrieval` on the `develop` branch, after
`source scripts/sol_env.sh`. Nothing here trains on CRBench: model selection uses the val splits of
ChartQA and Chart-to-Text, and the CRBench-overlap charts in `data/processed/excluded_charts.txt` are
dropped.

## What each step produces

| Step | Command | Output | Report row |
|---|---|---|---|
| 0 | encode CRBench with frozen Long-CLIP-L | `cache/crbench/emb/lc_*.npy` | Long-CLIP-L, not fine-tuned (`zs_lc`) |
| 1 (optional) | Qwen insights for training charts | `cache/<source>/qwen_insight.shard*.jsonl` | used by step 2 |
| 2a | fine-tune with hard negatives | `runs/longclip_ft/best/` | fine-tuned + hard negatives (`zs_lcft`) |
| 2b | fine-tune without hard negatives | `runs/longclip_ft_nohn/best/` | fine-tuned, in-batch only (`zs_lcftnohn`) |
| 3 | encode all sources with each fine-tuned model | `cache/<source>/emb/lcft*_*.npy` | inputs to steps 4–5 |
| 4 | train the fusion gates | `runs/fusion_<image>_<mode>/gate.pt` | query-aware fusion |
| 5 | evaluate on CRBench, rerank, significance | `results/crbench_ft/` | all rows |

## Step 0: download the models and measure the starting point (about 20 min)

```bash
salloc -p public -q class -t 0-1 -c 4
MODELS="zer0int/LongCLIP-L-Diffusers BAAI/bge-reranker-v2-m3" bash scripts/sol_download_models.sh
exit

sbatch scripts/sol_run.sbatch bash -c '
  python -m qacr.encode.clip --source crbench --set clip.model=zer0int/LongCLIP-L-Diffusers clip.name=lc &&
  python -m qacr.evaluate.run --name crbench_lc --methods zs_desc zs_lc zs_lc_desc'
cat results/crbench_lc/summary.md
```

`zs_lc` should land near the paper's frozen Long-CLIP-L (about 55 nDCG@10 overall). If it is far below,
check the job log: it prints the text token limit (should be 248) and `direct resize (224, 224)`.

## Step 1 (optional): ChartFinder-style insights (about 1–2 GPU-hours per source)

ChartFinder found that visual + statistics + task insights together work best. Our Qwen descriptions
already cover the visual and statistics side; this adds all three as short lines.

```bash
for SRC in chartqa c2t_statista c2t_pew; do      # one source at a time (job limits)
  sbatch --export=ALL,SOURCE=$SRC,PROMPT=insight --array=0-3%2 scripts/sol_qwen_server.sbatch
done
```

Fine-tuning uses them automatically when present (`finetune.text_weights.insight`). Skip this step for
the first round; add it as its own row afterwards.

## Step 2: fine-tune, with and without hard negatives (about 2–4 h each, run both at once)

```bash
sbatch -t 0-12 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip \
  --set finetune.run_name=longclip_ft finetune.hard_negatives.enabled=true

sbatch -t 0-12 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip \
  --set finetune.run_name=longclip_ft_nohn finetune.hard_negatives.enabled=false
```

Watch progress in `runs/<run_name>/log.jsonl`:

- `epoch -1` is the frozen model on our validation charts (the before number);
- each epoch has `train_loss`, `val/mrr`, `val/recall@1`; with hard negatives also
  `hn/charts_with_negatives` and how many candidates were skipped as near-duplicates, same title or
  labelled relevant (these would be false negatives);
- `runs/<run_name>/best/` always holds the epoch with the best validation MRR.

Settings (all under `finetune:` in `configs/default.yaml`, changeable with `--set`):

| Setting | Default | Notes |
|---|---|---|
| `model` | `zer0int/LongCLIP-L-Diffusers` | original Long-CLIP-L in transformers format |
| `lr`, `epochs`, `batch_size` | 2e-6, 10, 256 | paper: 1e-6, 20 epochs, 256. If out of GPU memory: `finetune.batch_size=128` |
| `resize` | `direct` | whole chart resized, no center crop (as in the paper) |
| `text_weights` | query 0.4, desc 0.4, meta 0.1, insight 0.1 | which text is paired with a chart in each batch |
| `hard_negatives.enabled` | `true` | the switch for the ablation |
| `hard_negatives.per_query`, `rank_min`, `rank_max` | 1, 3, 50 | one mined negative image per chart, taken from ranks 3–50 |
| `hard_negatives.phash_max_distance` | 4 | near-duplicate images are never used as negatives |

## Step 3: encode with the fine-tuned models (about 20–30 min per model)

The fusion gate trains on the val splits of the training sources, so those are encoded too.

```bash
sbatch -G a100:1 scripts/sol_run.sbatch bash -c '
  for s in chartqa c2t_statista c2t_pew crbench; do
    python -m qacr.encode.clip --source $s --set clip.model=runs/longclip_ft/best clip.name=lcft &&
    python -m qacr.encode.clip --source $s --set clip.model=runs/longclip_ft_nohn/best clip.name=lcftnohn
  done'
```

## Step 4: train the query-aware fusion gates (minutes)

```bash
sbatch scripts/sol_run.sbatch bash -c '
  for img in lcft lcftnohn; do
    python -m qacr.fusion_gate --set fusion.image=$img fusion.mode=query &&
    python -m qacr.fusion_gate --set fusion.image=$img fusion.mode=global
  done'
```

Each run writes `runs/fusion_<img>_<mode>/gate.pt` and `log.jsonl` (hold-out MRR and mean α per epoch).
`global` (one α for every query) is the ablation that shows whether choosing α per query helps.

## Step 5: evaluate everything on CRBench

```bash
sbatch scripts/sol_run.sbatch python -m qacr.evaluate.run --name crbench_ft \
  --methods zs_desc zs_lc zs_lcft zs_lcftnohn zs_lcft_desc zs_lcftnohn_desc \
            rerank_zs_desc rerank_fusion_lcft_query rerank_fusion_lcftnohn_query \
  --gates runs/fusion_lcft_query/gate.pt runs/fusion_lcft_global/gate.pt \
          runs/fusion_lcftnohn_query/gate.pt runs/fusion_lcftnohn_global/gate.pt
cat results/crbench_ft/summary.md
```

Significance against the benchmark-style rows (paired bootstrap):

```bash
R=results/crbench_ft/per_query
for pair in "zs_lcft zs_lc" "zs_lcftnohn zs_lc" "zs_lcft zs_lcftnohn" \
            "fusion_lcft_query zs_desc" "fusion_lcft_query fusion_lcft_global" \
            "rerank_fusion_lcft_query zs_desc"; do
  set -- $pair
  python -m qacr.evaluate.significance $R/$1.jsonl $R/$2.jsonl --metric ndcg@10
done
```

## Reading the results

| Row | Compare with | What it shows |
|---|---|---|
| `zs_lc` | paper's Long-CLIP-L (about 55.9) | our setup reproduces the starting point |
| `zs_lcftnohn` | `zs_lc`, ChartFinder (64.7) | our version of the ChartFinder recipe (in-batch negatives only) |
| `zs_lcft` | `zs_lcftnohn` | effect of hard negatives |
| `fusion_lcft_query` | `fusion_lcft_global`, `zs_desc` (69.3), ChartFinder | per-query α vs one α; image + description vs either alone |
| `rerank_fusion_lcft_query` | everything | final system |

ChartFinder's published nDCG@10 is 66.90 (precise) and 61.40 (fuzzy), about 64.7 over all 326 queries.
The summary reports precise and fuzzy separately as well.
