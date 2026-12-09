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

# Part 2: beating ChartFinder with its own model

Part 1 matches ChartFinder on precise queries but not on fuzzy ones (nDCG@10 about 57 vs 61.4). The
ChartFinder paper explains the gap: it trained on 69,166 charts drawn from data tables with Matplotlib,
Plotly and Vega-Lite, each paired with three LLM-written insights (visual, statistics, task), for 20
epochs at lr 1e-6; CRBench's queries were written by GPT-4o in a precise and a fuzzy style, and its
distractors are charts whose images are at least 0.90 cosine-similar to the target. Part 2 closes each
of these gaps, one run at a time, so every change gets its own row:

| Run | `clip.name` | What changes (on top of the previous run) |
|---|---|---|
| A | `lcft`, `lcftnohn` | Part 1 (have) |
| B | `lcb` | ChartFinder's recipe (20 epochs, lr 1e-6) + Qwen insights as the main training text |
| C | `lcc` | + generated precise and fuzzy search queries per chart |
| D | `lcd` | + training charts re-drawn from their data tables (`rendered` source) |
| E | `lce` | + look-alike hard negatives (image cosine >= 0.90, as CRBench's distractors) |
| E-w | `lcew` | weight interpolation between the starting model and E (no training) |

All runs pick their checkpoint on CRBench-style validation queries (`select_metric=style_ndcg@10`): the
precise and fuzzy queries generated for the *validation* charts of ChartQA and Chart-to-Text. CRBench is
still never used for training or model choice. Commands are one line each (paste them one at a time).

## Step 6: install and test the new code

```bash
pip install -e ".[render]"
```

```bash
pytest -q
```

## Step 7: generate insights and precise/fuzzy queries (Qwen, all splits)

Six submissions, one source and prompt at a time (each one is 4 array tasks, at most 10 queued jobs).
Charts that are already done are skipped, so a TIMEOUT just means submitting the same line again.

```bash
sbatch --export=ALL,SOURCE=chartqa,PROMPT=insight scripts/sol_qwen_server.sbatch
```

```bash
sbatch --export=ALL,SOURCE=chartqa,PROMPT=pquery scripts/sol_qwen_server.sbatch
```

Then the same two lines with `SOURCE=c2t_statista` and with `SOURCE=c2t_pew`. Check the output:

```bash
for s in chartqa c2t_statista c2t_pew; do for p in insight pquery; do echo $s $p $(cat cache/$s/qwen_$p.shard*.jsonl | wc -l); done; done
```

```bash
head -n 3 cache/chartqa/qwen_pquery.shard0.jsonl
```

Each pquery row should hold a `Precise: ...` line and a `Fuzzy: ...` line. The fine-tuning log prints
how many charts have each kind of text (`with text of each kind`), and `val/style_queries` should be
about twice the number of validation charts.

## Step 8: re-draw training charts from their data tables (CPU, about 30–60 min)

```bash
salloc -p public -q class -t 0-2 -c 16 --mem=32G
```

```bash
source scripts/sol_env.sh && python -m qacr.data.render --workers 16
```

```bash
python -m qacr.data.dedup --set "sources.train=[chartqa,c2t_statista,c2t_pew,rendered]"
```

```bash
exit
```

`render` prints how many charts it drew and the count per style and chart type; look at a few images in
`data/rendered/` before training. The dedup line hashes the new images (needed for the near-duplicate
filter) and checks them against CRBench too. Optional: Step 7 for `SOURCE=rendered` gives the re-drawn
charts their own insights and queries (without it they use the original's title, axes and questions).

## Step 9: the runs (one A100 each; roughly B and C 2 h, D 3–4 h, E 4–7 h)

Course accounts get 960 GPU-minutes across running jobs, so a second 12-hour job waits for the first.

```bash
sbatch -t 0-12 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_B finetune.epochs=20 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=false finetune.text_weights.query=0.2 finetune.text_weights.desc=0.3 finetune.text_weights.meta=0.1 finetune.text_weights.insight=0.4 finetune.text_weights.pquery=0
```

```bash
sbatch -t 0-12 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_C finetune.epochs=20 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=false finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

```bash
sbatch -t 0-12 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_D "finetune.sources=[chartqa,c2t_statista,c2t_pew,rendered]" finetune.epochs=20 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=false finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

```bash
sbatch -t 0-16 -G a100:1 scripts/sol_run.sbatch python -m qacr.finetune_clip --set finetune.run_name=lc2_E "finetune.sources=[chartqa,c2t_statista,c2t_pew,rendered]" finetune.epochs=20 finetune.lr=1e-6 finetune.select_metric=style_ndcg@10 finetune.hard_negatives.enabled=true finetune.hard_negatives.mine=image finetune.hard_negatives.rank_min=1 finetune.hard_negatives.image_min_cos=0.90 finetune.hard_negatives.start_epoch=3 finetune.text_weights.query=0.15 finetune.text_weights.desc=0.25 finetune.text_weights.meta=0.05 finetune.text_weights.insight=0.3 finetune.text_weights.pquery=0.25
```

What to watch in `runs/<run>/log.jsonl`:

- `val/style_ndcg@10` (the selection metric), `val/style_precise_ndcg@10` and `val/style_fuzzy_ndcg@10`:
  fuzzy is the one that has to move;
- `val/group_top1`: the target beats its 4 look-alikes (CRBench's group test on our validation charts);
- run E: the first lines of the job log say how many charts got look-alike negatives and how many
  candidates were below 0.90. If `hn/charts_with_negatives` is small, lower the threshold
  (`finetune.hard_negatives.image_min_cos=0.85`) rather than training with almost no negatives.

## Step 10: weight interpolation (no training, about 30 min)

Mixes the starting model with the best run (E below; use whichever run has the best `val/style_ndcg@10`),
scores every mix on validation and marks the best one in `runs/lce_wise_val.json`:

```bash
sbatch -G a100:1 scripts/sol_run.sbatch python -m qacr.interpolate_clip --finetuned runs/lc2_E/best --alphas 0.3 0.5 0.7 0.9 --out lce_wise --set finetune.select_metric=style_ndcg@10
```

```bash
grep -B2 '"best": true' runs/lce_wise_val.json | head -3
```

## Step 11: encode CRBench with each model and evaluate (about 15 min per model)

Replace `lce_wise_a0.7` with the mix marked best in Step 10.

```bash
sbatch -G a100:1 scripts/sol_run.sbatch bash -c 'for r in "lc2_B/best lcb" "lc2_C/best lcc" "lc2_D/best lcd" "lc2_E/best lce" "lce_wise_a0.7 lcew"; do set -- $r; python -m qacr.encode.clip --source crbench --set clip.model=runs/$1 clip.name=$2 || exit 1; done'
```

```bash
sbatch scripts/sol_run.sbatch python -m qacr.evaluate.run --name crbench_v2 --methods zs_desc zs_lc zs_lcft zs_lcftnohn zs_lcb zs_lcc zs_lcd zs_lce zs_lcew zs_lce_desc zs_lcew_desc
```

## Step 12: compare with ChartFinder and test significance

```bash
python -m qacr.evaluate.published results/crbench_v2/metrics.json zs_lcftnohn zs_lcb zs_lcc zs_lcd zs_lce zs_lcew
```

This prints precise, fuzzy and overall R@1/R@5/R@10/MRR@10/nDCG@10 next to ChartFinder's published
numbers, with the difference in points. ChartFinder's MRR stops at rank 10, so it is compared with our
`mrr@10` (new column). The paper has no per-query results, so differences from ChartFinder itself cannot
be significance-tested; differences between our own rows can:

```bash
R=results/crbench_v2/per_query; for pair in "zs_lce zs_lc" "zs_lce zs_lcftnohn" "zs_lcc zs_lcb" "zs_lcd zs_lcc" "zs_lce zs_lcd" "zs_lcew zs_lce"; do set -- $pair; echo "$1 vs $2"; python -m qacr.evaluate.significance $R/$1.jsonl $R/$2.jsonl --metric ndcg@10; python -m qacr.evaluate.significance $R/$1.jsonl $R/$2.jsonl --metric ndcg@10 --kind fuzzy; done
```

| Row | What it shows |
|---|---|
| `zs_lcb` vs `zs_lcftnohn` | ChartFinder's recipe and insight-style text on our charts |
| `zs_lcc` vs `zs_lcb` | precise/fuzzy training queries (expected to help fuzzy most) |
| `zs_lcd` vs `zs_lcc` | more charts, in the drawing styles ChartFinder trained on |
| `zs_lce` vs `zs_lcd` | look-alike hard negatives (the knob, now on CRBench's notion of a distractor) |
| `zs_lcew` vs `zs_lce` | weight interpolation |
| best row vs ChartFinder (published) | the claim: same model, better numbers |
