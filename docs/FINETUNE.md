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
| 3 | encode all sources with each fine-tuned model | `cache/<source>/emb/lcft*_*.npy` | inputs to steps 4-5 |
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

## Step 1 (optional): ChartFinder-style insights (about 1-2 GPU-hours per source)

ChartFinder found that visual + statistics + task insights together work best. Our Qwen descriptions
already cover the visual and statistics side; this adds all three as short lines.

```bash
for SRC in chartqa c2t_statista c2t_pew; do      # one source at a time (job limits)
  sbatch --export=ALL,SOURCE=$SRC,PROMPT=insight --array=0-3%2 scripts/sol_qwen_server.sbatch
done
```

Fine-tuning uses them automatically when present (`finetune.text_weights.insight`). Skip this step for
the first round; add it as its own row afterwards.

## Step 2: fine-tune, with and without hard negatives (about 2-4 h each, run both at once)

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
| `hard_negatives.per_query`, `rank_min`, `rank_max` | 1, 3, 50 | one mined negative image per chart, taken from ranks 3-50 |
| `hard_negatives.phash_max_distance` | 4 | near-duplicate images are never used as negatives |

## Step 3: encode with the fine-tuned models (about 20-30 min per model)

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

# Part 2: beating ChartFinder with its own model

Part 1 matches ChartFinder on precise queries but not on fuzzy ones (nDCG@10 about 57 vs 61.4). The
ChartFinder paper explains the gap: it trained on 69,166 charts drawn from data tables with Matplotlib,
Plotly and Vega-Lite, each paired with three LLM-written insights (visual, statistics, task), for 20
epochs at lr 1e-6; CRBench's queries were written by GPT-4o in a precise and a fuzzy style, and its
distractors are charts whose images are at least 0.90 cosine-similar to the target. Part 2 closes these
gaps one run at a time. These are the runs we made, and the commands below reproduce them exactly.

| Run | `clip.name` | What it adds | Epochs | Checkpoint chosen by |
|---|---|---|---|---|
| D0 | `lcd0` | ChartFinder's recipe (lr 1e-6) on the original + re-drawn charts, no generated text | 20 | labelled validation MRR |
| C | `lcc` | Qwen insights + generated precise/fuzzy queries as training text (original charts) | 10 | generated-query nDCG@10 |
| D | `lcd` | C + the re-drawn charts | 10 | generated-query nDCG@10 |
| E | `lce` | D + look-alike hard negatives (image cosine >= 0.90, mined once, from epoch 3) | 10 | generated-query nDCG@10 |
| soups | `lcs2`-`lcs5` | weight averages of fine-tuned runs (no training) | - | generated-query nDCG@10 |

"Generated-query nDCG@10" (`select_metric=style_ndcg@10`) is measured on the precise and fuzzy queries that
Qwen wrote for the *validation* charts of ChartQA and Chart-to-Text. CRBench is never used for training or
model choice. Commands are one line each (paste them one at a time).

## Results (CRBench, all 326 queries)

| | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | precise nDCG@10 | fuzzy nDCG@10 |
|---|---|---|---|---|---|---|---|
| ChartFinder (published) | 45.1 | 78.2 | 82.5 | 58.9 | 64.7 | 66.9 | 61.4 |
| Part 1, in-batch (`lcftnohn`) | 42.9 | 75.8 | 82.8 | 57.3 | 63.5 | 67.8 | 57.2 |
| D0 | 42.9 | 77.9 | 82.2 | 57.5 | 63.6 | 66.6 | 59.0 |
| C | 46.6 | 77.3 | 85.3 | 60.0 | 66.2 | 69.0 | 62.0 |
| D | 46.9 | 78.5 | 84.4 | 60.7 | 66.6 | 70.1 | 61.3 |
| **E** | **47.5** | **79.4** | **86.8** | **61.3** | **67.5** | **70.1** | **63.8** |
| Soup of C, D, E (`lcs4`, best soup on validation) | 47.5 | 79.1 | 84.4 | 61.1 | 66.8 | 70.2 | 61.7 |

E beats ChartFinder on every overall metric. Paired bootstrap (nDCG@10): E vs `lcftnohn` +4.0 [2.0, 6.0]
(fuzzy only +6.6 [3.7, 9.8]); E vs D, the look-alike negatives alone, +1.0 [−0.2, 2.1] overall and +2.5
[0.3, 4.8] on fuzzy queries; description + E (50/50) vs description +6.7 [4.1, 9.5]. On validation, E and
the C/D/E soup tie (60.9); the soup does not help on CRBench.

## Step 6: install and test the new code

```bash
pip install -e ".[render]"
```

```bash
sbatch scripts/sol_run.sbatch pytest -q
```

## Step 7: generate insights and precise/fuzzy queries (Qwen, all splits; about 4 GPU-hours in total)

Six jobs: two prompts for three sources. A smaller request (3 h, 8 CPUs, 48 GB) starts much sooner than
the script's default, and a job that hits its limit is simply resubmitted (finished charts are skipped).
At most 10 queued jobs per user, so submit two or three at a time.

```bash
for s in chartqa c2t_statista c2t_pew; do sbatch -t 0-3 -c 8 --mem=48G --array=0-1 --export=ALL,SOURCE=$s,PROMPT=pquery scripts/sol_qwen_server.sbatch; done
```

```bash
for s in chartqa c2t_statista c2t_pew; do sbatch -t 0-3 -c 8 --mem=48G --array=0-1 --export=ALL,SOURCE=$s,PROMPT=insight scripts/sol_qwen_server.sbatch; done
```

Check that each source has about one row per chart (minus the charts excluded for CRBench overlap):

```bash
for s in chartqa c2t_statista c2t_pew; do for p in pquery insight; do echo $s $p $(cat cache/$s/qwen_$p.shard*.jsonl 2>/dev/null | wc -l); done; done
```

We got 17,035 (ChartQA), 34,623 (Statista) and 5,350 (Pew) for each prompt. Each pquery row holds a
`Precise: ...` and a `Fuzzy: ...` line; the fine-tuning log prints how many charts have each kind of text.

## Step 8: re-draw training charts from their data tables (CPU only, about 30 min)

```bash
sbatch -p public -q class -t 0-3 -c 16 --mem=32G -o logs/render_%j.out --wrap "source scripts/sol_env.sh && python -m qacr.data.render --workers 16 && python -m qacr.data.dedup --set 'sources.train=[chartqa,c2t_statista,c2t_pew,rendered]'"
```

This drew 39,177 charts; the dedup step hashed them and excluded 54 that are too close to CRBench charts.
Look at a few images in `data/rendered/` before training.

## Step 9: the training runs (one A100 each)

D0 needs only Step 8; C, D and E need Steps 7 and 8. Course accounts get 960 GPU-minutes across running
jobs, so the time limits below let C, D and E run together.

D0 (about 3.3 h):

```bash
sbatch -t 0-8 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_D0 "finetune.sources=[chartqa,c2t_statista,c2t_pew,rendered]" finetune.epochs=20 finetune.lr=1e-6 finetune.hard_negatives.enabled=false
```

C (about 55 min):

```bash
sbatch -t 0-2 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_C finetune.epochs=10 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=false finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

D (about 1.5 h):

```bash
sbatch -t 0-3 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_D "finetune.sources=[chartqa,c2t_statista,c2t_pew,rendered]" finetune.epochs=10 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=false finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

E (under 3 h):

```bash
sbatch -t 0-4 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_E "finetune.sources=[chartqa,c2t_statista,c2t_pew,rendered]" finetune.epochs=10 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=true finetune.hard_negatives.mine=image finetune.hard_negatives.rank_min=1 finetune.hard_negatives.image_min_cos=0.90 finetune.hard_negatives.start_epoch=3 finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

What to watch in `runs/<run>/log.jsonl`: `val/style_ndcg@10` (the selection metric) and its precise and
fuzzy parts, and `val/group_top1` (the target beats its 4 look-alikes). The best epochs we got: C 59.9,
D 60.6, E 60.9 generated-query nDCG@10. For E, the job log's first lines say how many charts got
look-alike negatives; if very few do, lower `image_min_cos` (for example 0.85).

```bash
source scripts/sol_env.sh && for r in lc2_C lc2_D lc2_E; do python -c "import json; rows=[json.loads(l) for l in open('runs/$r/log.jsonl')]; b=max(rows[1:], key=lambda x: x['val/style_ndcg@10']); print('$r best epoch', b['epoch'], 'style %.4f precise %.4f fuzzy %.4f group %.4f' % (b['val/style_ndcg@10'], b['val/style_precise_ndcg@10'], b['val/style_fuzzy_ndcg@10'], b['val/group_top1']))"; done
```

## Step 10: model soups (no training, about 35 min per pair of soups)

Average the weights of runs that start from the same model, score each soup on the validation charts, and
keep a soup only if it beats the best single run on validation (`runs/<out>_val.json`):

```bash
sbatch -t 0-2 -G a100:1 scripts/sol_run.sbatch bash -c 'python -m qacr.interpolate_clip --soup runs/lc2_C/best runs/lc2_D/best runs/lc2_E/best --out soupcde --set finetune.select_metric=style_ndcg@10 && python -m qacr.interpolate_clip --soup runs/longclip_ft_nohn/best runs/lc2_D0/best runs/lc2_E/best --out soupall --set finetune.select_metric=style_ndcg@10'
```

(`python -m qacr.interpolate_clip --finetuned runs/lc2_E/best --alphas 0.3 0.5 0.7` makes WiSE-FT mixes with
the starting model in the same way; we did not use them.)

## Step 11: encode CRBench with each model and evaluate (about 15 min per model)

```bash
sbatch -t 0-3 -G a100:1 scripts/sol_run.sbatch bash -c 'for r in "lc2_D0/best lcd0" "lc2_C/best lcc" "lc2_D/best lcd" "lc2_E/best lce" "soupcde lcs4"; do set -- $r; python -m qacr.encode.clip --source crbench --set clip.model=runs/$1 clip.name=$2 || exit 1; done && python -m qacr.evaluate.run --name crbench_part2 --methods zs_desc zs_lc zs_lcftnohn zs_lcd0 zs_lcc zs_lcd zs_lce zs_lcs4 zs_lcc_desc zs_lce_desc'
```

```bash
cat results/crbench_part2/summary.md
```

## Step 12: compare with ChartFinder and test significance

```bash
python -m qacr.evaluate.published results/crbench_part2/metrics.json zs_lcftnohn zs_lcd0 zs_lcc zs_lcd zs_lce zs_lcs4
```

This prints precise, fuzzy and overall R@1/R@5/R@10/MRR@10/nDCG@10 next to ChartFinder's published
numbers, with the difference in points (ChartFinder's MRR stops at rank 10, so it is compared with our
`mrr@10`). The paper has no per-query results, so differences from ChartFinder itself cannot be
significance-tested; differences between our own rows can:

```bash
R=results/crbench_part2/per_query; for pair in "zs_lcc zs_lcftnohn" "zs_lcd zs_lcftnohn" "zs_lce zs_lcftnohn" "zs_lce zs_lcd" "zs_lce_desc zs_desc"; do set -- $pair; echo "$1 vs $2"; python -m qacr.evaluate.significance $R/$1.jsonl $R/$2.jsonl --metric ndcg@10; python -m qacr.evaluate.significance $R/$1.jsonl $R/$2.jsonl --metric ndcg@10 --kind fuzzy; done
```
