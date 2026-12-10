# Query-Aware Chart Retrieval: multi-view fusion and Long-CLIP fine-tuning

CSE 576 course project (Arizona State University, Fall 2026): Harshvardhan Solanki, Parneet Kaur, Nandika Taneja, Yash Ravindra Charde.

This is the `yash` branch: Yash Ravindra Charde's study, which built the shared pipeline and asks two questions. Can descriptions, tables and chart images be combined per query? And can ChartFinder's own model, Long-CLIP-L, be fine-tuned past its published numbers? Everything here is merged into [`main`](https://github.com/Yash-Charde/query-aware-chart-retrieval); the README there also covers the other three studies.

Given a natural-language question, retrieve the chart that answers it from a large collection. Every chart is read once, offline, into several views:

- a **description** written by Qwen2.5-VL-7B (chart type, axes, trend, extremes);
- a **data table** extracted by DePlot, plus the title and axis text;
- an **image embedding** from a CLIP-style model (Long-CLIP-L, the model behind the published ChartFinder system, frozen or fine-tuned here; SigLIP 2 also supported).

A query is matched against each view, the view scores are combined (fixed weights, or a learned per-query weight α(q)), and an optional cross-encoder reranks the top 100. Everything is evaluated on all 21,862 charts and 326 queries of [CRBench](https://huggingface.co/datasets/lutaoyan/CRBench), which is never used for training.

```mermaid
flowchart LR
  subgraph offline["Offline, once per chart"]
    img[Chart image] --> qwen[Qwen2.5-VL] --> desc[Description] --> bge1[BGE]
    img --> deplot[DePlot] --> tab[Table / title / axes] --> bge2[BGE]
    img --> clip[Long-CLIP-L or SigLIP 2] --> zi[image vector]
  end
  subgraph online["Online, per question"]
    q[Question] --> qt[BGE + CLIP text encoders] --> s[view scores]
    bge1 --> s
    bge2 --> s
    zi --> s
    s --> gate["fixed or per-query weight α(q)"] --> rr[cross-encoder rerank, top 100] --> top[Top-K charts]
  end
```

## Results (CRBench, all 326 queries over 21,862 charts)

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---|---|---|---|---|---|
| ChartFinder, published (fine-tuned Long-CLIP-L) | 45.1 | 78.2 | 82.5 | 58.9* | 64.7 | - |
| Long-CLIP-L image, frozen | 41.1 | 69.9 | 78.8 | 54.8 | 60.0 | 79.1 |
| Fine-tuned, ChartFinder recipe + re-drawn charts (`lcd0`) | 42.9 | 77.9 | 82.2 | 58.2 | 63.6 | 81.0 |
| Fine-tuned on generated precise/fuzzy queries + insights (`lcc`) | 46.6 | 77.3 | 85.3 | 60.6 | 66.2 | 81.6 |
| ... + re-drawn charts (`lcd`) | 46.9 | 78.5 | 84.4 | 61.5 | 66.6 | 83.7 |
| **... + look-alike hard negatives (`lce`)** | **47.5** | **79.4** | **86.8** | **61.9** | **67.5** | **83.4** |
| Qwen description (BGE), untrained | 50.6 | 81.6 | 87.4 | 64.0 | 69.3 | 84.7 |
| Description + `lce`, 50/50 after per-query z-scoring | 55.2 | 89.6 | 95.1 | 70.0 | 76.0 | 87.4 |
| Description + fine-tuned Long-CLIP-L, learned per-query α | 50.9 | 82.5 | 89.3 | 65.6 | 71.0 | 85.3 |
| Description + table, 50/50 | 20.2 | 46.3 | 60.4 | 32.8 | 38.4 | 73.3 |
| **Description + cross-encoder rerank, top 100** | **69.0** | **95.4** | **98.2** | **81.3** | **85.4** | **93.6** |

Values in %. Group top-1 = how often the target ranks above its 4 look-alike charts (chance 20%). ChartFinder's numbers are computed from the precise (195 queries) and fuzzy (131) scores in [Wu et al., 2025](https://arxiv.org/abs/2505.10043); `python -m qacr.evaluate.published` prints the full comparison.

\*ChartFinder's MRR is cut at rank 10; `lce` has MRR@10 61.3. The best fine-tuned model, `lce`, beats the published ChartFinder on every overall metric (nDCG@10 70.1 vs 66.9 on precise and 63.8 vs 61.4 on fuzzy queries) and gains +4.0 nDCG@10 over the first fine-tune (paired bootstrap, 95% CI [2.0, 6.0]; +6.6 on fuzzy queries). Fusing it with the description view adds +6.7 [4.1, 9.5] over the description alone, while adding the DePlot table view hurts. A learned per-query α does worse than one global α (−1.4 [−2.6, −0.3]), and cross-encoder reranking is the best system overall (+16.2 [12.8, 19.7]). How to reproduce the fine-tuned models: [docs/FINETUNE.md](docs/FINETUNE.md), Part 2.

## What this branch holds

- The shared pipeline in `src/qacr/`: data loaders and CRBench-overlap removal (`data/`), the DePlot and Qwen2.5-VL passes (`preprocess/`), BGE and CLIP / Long-CLIP / SigLIP encoders (`encode/`), and evaluation, cross-encoder reranking and paired-bootstrap tests (`evaluate/`).
- `model/` and `train.py`: the description-table retriever with six gate modes; `fusion_gate.py`: fixed and learned per-query fusion of the description and image views.
- `finetune_clip.py`: fine-tuning of Long-CLIP-L (ChartFinder's model) on generated precise/fuzzy queries and insights (`qwen_describe.py --prompt pquery` / `insight`), with look-alike hard negatives and checkpoint selection on generated validation queries; `data/render.py`: charts re-drawn from their tables in three styles; `interpolate_clip.py`: model soups and WiSE-FT.
- `evaluate/published.py`: side-by-side comparison with the published ChartFinder numbers, including MRR@10.
- `docs/FINETUNE.md`: every fine-tuning run step by step; `docs/SOL.md` and `scripts/sol_*`: ASU Sol setup and SLURM jobs; `configs/default.yaml`: every setting.
- `tests/`: 53 unit tests and a synthetic end-to-end run, checked by CI on every push.

## Repository layout

```
configs/default.yaml       every setting; override with --set key=value
scripts/                   dataset download, ASU Sol setup and SLURM jobs (see docs/SOL.md)
src/qacr/
  data/                    loaders → data/processed/<source>/{charts,queries}.jsonl, CRBench-overlap check
  preprocess/              DePlot and Qwen passes (resumable, shardable), table parsing, reliability features
  encode/bge.py            frozen BGE → cache/<source>/emb/*.npy
  encode/clip.py           CLIP/Long-CLIP/SigLIP on chart images + queries (direct resize, as ChartFinder)
  finetune_clip.py         fine-tune Long-CLIP-L (ChartFinder's model) on our charts; hard negatives on/off
  fusion_gate.py           query-aware alpha between the description view and the (fine-tuned) image view
  model/                   projection heads, six gate modes, contrastive loss
  train.py                 training loop, hard-negative mining, best-MRR checkpoint
  index.py                 FAISS index build + live search
  evaluate/                metrics, baselines, significance test, DePlot error rate, annotator agreement
tests/                     unit tests + a synthetic end-to-end run (CPU, ~15 s)
docs/TASKS.md              task board by proposal phase
docs/SOL.md                step-by-step guide for ASU's Sol cluster
```

`data/raw`, `data/processed`, `cache`, `runs` and `results` are git-ignored. Share large caches through a shared Sol folder or Google Drive, not git.

## Setup

**Dependencies:** Python ≥ 3.10, PyTorch, Hugging Face `transformers` (≥ 4.49), `accelerate`, `huggingface_hub`, `faiss-cpu`, `numpy`, `pandas`, `pyarrow`, `pillow`, `imagehash`, `rank-bm25`, `pyyaml`, `tqdm` (full list in `pyproject.toml`). Running Qwen2.5-VL at scale uses a vLLM server (on ASU Sol: RC's shared vLLM container, see `docs/SOL.md`). A GPU is needed for preprocessing, encoding, fine-tuning and reranking; training the small heads and evaluation run on a laptop.


```bash
conda create -n qacr python=3.11 -y && conda activate qacr
pip install torch                        # pick the build for your machine from pytorch.org
pip install -e ".[models,dev]"
make test                                # 53 tests should pass
```

## Running the pipeline

Steps 3 and 4 need a GPU. Everything else runs on a laptop, because training only touches small MLPs over cached vectors.

### 1. Download and prepare the data

```bash
bash scripts/download_data.sh            # ChartQA + Chart-to-Text (GitHub), CRBench (Hugging Face)
python -m qacr.data.crbench --inspect    # quick check: 21,862 charts, 195 precise + 131 fuzzy queries, 247 groups
```

CRBench needs no configuration. Its 21,862 charts are stored inside 9 `.arrow` files; `prepare` extracts them once to `data/raw/CRBench/corpus/`. Each query in `precise.json` (195, content-based) and `fuzzy.json` (131, purpose-based) names its target chart through `origin_path`. Each query also belongs to a group in `images_sorted/<id>/` of 5 visually similar charts (the target plus 4 look-alikes), which evaluation uses as a second, harder test. Then:

```bash
python -m qacr.data.prepare              # all four sources
```

Expected counts (the first three were checked against the real files):

| Source | Charts (train / val / test) | Queries |
|---|---|---|
| ChartQA (augmented) | 15,474 / 680 / 987 | 20,901 / 960 / 1,250 |
| Chart-to-Text Statista | 24,368 / 5,221 / 5,222 | ≈27.8k in total (pseudo-queries) |
| Chart-to-Text Pew | 6,500 / 1,392 / 1,393 | ≈7.3k in total after filtering |
| CRBench | 21,862 (test only) | 326 (195 precise + 131 fuzzy), each with a 5-chart look-alike group |

### 2. Remove training charts that also appear in CRBench

```bash
python -m qacr.data.dedup                # → data/processed/excluded_charts.txt + dedup_report.json
```

### 3. Offline GPU passes (DePlot and Qwen, once per chart)

```bash
python -m qacr.preprocess.deplot --source chartqa --limit 50          # try a few first, then drop --limit
python -m qacr.preprocess.qwen_describe --source chartqa --limit 50
python -m qacr.preprocess.qwen_describe --source crbench --prompt metadata   # text for the metadata baseline
```

Run every source: `chartqa`, `c2t_statista`, `c2t_pew` and `crbench`. Add `--skip-excluded` to skip charts removed in step 2. Jobs resume where they stopped. To split one source over several GPUs (or teammates), use `--shard i --num-shards n`. On ASU Sol, follow **[docs/SOL.md](docs/SOL.md)**, e.g. `sbatch --export=ALL,STEP=qwen,SOURCE=crbench scripts/sol_gpu_job.sbatch`.

**Compute.** That's about 83k charts. Qwen-7B is the expensive part: at roughly 1-2 s per chart on one A100 with plain transformers, it comes to tens of GPU-hours. For the full run, use `--set qwen.backend=server` with any OpenAI-compatible vLLM server (on Sol: `scripts/sol_qwen_server.sbatch`, which uses RC's shared vLLM container), and `qwen.model=Qwen/Qwen2.5-VL-3B-Instruct` while developing. DePlot is much cheaper.

### 4. Encode with frozen BGE

```bash
python -m qacr.encode.bge --source chartqa      # repeat per source
```

### 5. First results: zero-shot baselines and DePlot quality

```bash
python -m qacr.evaluate.run                                   # zs_desc, zs_table, zs_equal, zs_meta, bm25_meta, rrf
python -m qacr.evaluate.deplot_quality --source chartqa --split val
```

#### 5b. Image view: CLIP, Long-CLIP or SigLIP 2

ChartFinder, the published CRBench baseline, is CLIP-based: it matches the question against the chart image itself. To test that idea on our own setup, encode the CRBench images and queries with frozen CLIP ViT-L/14 and evaluate three extra methods:

```bash
python -m qacr.encode.clip --source crbench        # needs the CRBench images in data/raw/CRBench/corpus
python -m qacr.evaluate.run --methods zs_desc zs_clip zs_clip_desc rrf_clip_desc --name crbench_clip
```

| Method | What it scores |
|---|---|
| `zs_clip` | CLIP: query text vs chart image, no description or table |
| `zs_clip_desc` | CLIP image score + our description score, each z-scored per query, mixed 50/50 (`clip.fusion_weight`) |
| `rrf_clip_desc` | Reciprocal rank fusion of `zs_clip` and `zs_desc` |

CLIP reads at most 77 tokens of a query; the encoder logs how many queries were truncated. Other CLIP-style models work the same way, for example `--set clip.model=openai/clip-vit-large-patch14-336 clip.name=clip336` (then the methods are `zs_clip336`, ...), or SigLIP with `clip.model=google/siglip-so400m-patch14-384 clip.name=siglip`. The CLIP methods are also part of the default `qacr.evaluate.run` list once the vectors exist.

#### Upgrades to description retrieval: view fusion and reranking

Two training-free upgrades that build on our text views, with fixed settings (nothing tuned on CRBench):

```bash
python -m qacr.evaluate.run --name crbench_rerank --methods zs_desc fuse_desc_meta rerank_zs_desc rerank_fuse_desc_meta
```

| Method | What it does |
|---|---|
| `fuse_desc_meta` | Averages the description and title/axis scores after z-scoring each per query (any views joined by `_`: `desc`, `table`, `meta`, `clip`) |
| `rerank_zs_desc` | A cross-encoder (`BAAI/bge-reranker-v2-m3`) reads the query with each of the top 100 charts' title/axis text and description, and re-orders them |
| `rerank_fuse_desc_meta` | The same reranking on top of `fuse_desc_meta` |

Settings live under `rerank:` in `configs/default.yaml` (`top_k`, `doc_fields`, `model`).

#### Fine-tuning ChartFinder's model and query-aware fusion

See [docs/FINETUNE.md](docs/FINETUNE.md): fine-tune Long-CLIP-L with and without hard negatives (`finetune.hard_negatives.enabled`), then learn a per-query α between it and the description view (`python -m qacr.fusion_gate`), and evaluate with `--gates`.

### 6. Train the main model and every gate baseline

```bash
make train-all     # model.gate = sem_only, table_only, fixed, global, query_gate, reliability_gate
```

Each run writes `runs/<gate>/best.pt` (best validation MRR) and `log.jsonl` (loss, validation metrics, mean α per source). Use `--set train.seed=1 train.run_name=query_gate_s1` for extra seeds.

### 7. Evaluate, test significance, search

```bash
python -m qacr.evaluate.run --checkpoints runs/*/best.pt
python -m qacr.evaluate.significance results/crbench/per_query/query_gate.jsonl \
    results/crbench/per_query/global.jsonl --metric ndcg@10
python -m qacr.index build  --checkpoint runs/query_gate/best.pt
python -m qacr.index search --checkpoint runs/query_gate/best.pt --query "Honda overtakes Toyota after 2021"
```

`results/crbench/summary.md` has the main table: full-corpus ranking metrics plus `group top1` (how often the correct chart beats its 4 look-alikes). `metrics.json` adds the breakdowns by precise/fuzzy and by query type, plus mean α per query type. To get the query-type breakdown, two teammates each label all 326 queries in a copy of `data/annotations/crbench_qtypes.csv.template` (numerical / trend / comparison / mixed). Check agreement with `python -m qacr.evaluate.agreement a.csv b.csv`, resolve the disagreements, and save the final labels as `data/annotations/crbench_qtypes.csv`.

## Experiments → research questions

| RQ | Comparison | Command |
|---|---|---|
| RQ1: does a learned per-query weight help? | `query_gate` vs `sem_only`, `table_only`, `fixed`, `global`, zero-shot, RRF | steps 5-7 |
| Text views vs the chart image | `zs_desc` vs `zs_clip` (CLIP on the image, as in ChartFinder) and their fusions | step 5, CLIP baseline |
| RQ2: visually similar distractors | `group top1`: the correct chart vs its 4 look-alikes in each CRBench group (chance 20%); per-query-type results; α by type | step 7, `summary.md` / `metrics.json` |
| RQ3: transfer to BI charts | validation MRR (ChartQA/Chart-to-Text) vs CRBench | `log.jsonl` vs step 7 |
| RQ4: reliability-aware gate | `reliability_gate` vs `query_gate`; DePlot error rate; gold-table upper bound | below |

Gold-table upper bound (how much DePlot's mistakes cost): `python -m qacr.encode.bge --source chartqa --fields gold_table`, then evaluate on ChartQA test with `--source chartqa --split test --set table_field=gold_table` and compare with the same command without the override.

## Design decisions

1. **CRBench is used only for testing.** Section 3.1 of the proposal lists it in the training corpus, but training on it would leak the test set. Checkpoints are selected on the ChartQA and Chart-to-Text validation splits.
2. **Overlap is removed.** CRBench reuses Statista and Pew charts, which also appear in ChartQA and Chart-to-Text. `qacr.data.dedup` drops near-identical images (perceptual hash) and identical titles from training.
3. **"Separate" table encoder.** While BGE is frozen, a separate copy gives the same vectors as the shared one, so each text is encoded once. The branches differ through their own projection heads. Fine-tuning BGE (e.g. LoRA) would be the next step if the heads plateau.
4. **Head initialization.** All three heads start from the same orthogonal projection, so the untrained model scores like zero-shot BGE. In testing, randomly initialized heads started far below zero-shot and barely recovered.
5. **Single-index search.** For query-only gates, `[α·a₁·z_q ; (1−α)·a₂·z_q] · [z_sem ; z_table]` reproduces the fused score up to a per-query constant, so one FAISS search gives the exact ranking (checked in `tests/test_model.py`). The reliability gate depends on the chart, so it is scored by brute force; at ~22k charts that is still fast.
6. **Chart-to-Text pseudo-queries.** Statista uses the first caption sentence. Pew captions are article paragraphs whose first sentence is often unrelated to the chart, so Pew uses titles from `metadata.csv`. Garbled OCR-like titles are filtered out, which drops about 2k Pew queries; those charts stay in the pool as retrieval candidates.
7. **Training details.** The loss is a multi-positive InfoNCE on the fused score plus per-branch losses, so neither head is starved when the gate leans one way. Batches mix sources in fixed proportions, so the gate can't simply learn which dataset a query came from. Hard negatives are re-mined from the current model each epoch.

## Reproducing the main results

The full pipeline took about 33 A100 GPU-hours for Qwen and DePlot, plus about 4 GPU-hours for Long-CLIP-L fine-tuning and encoding. The order is:

1. `bash scripts/download_data.sh`, then `python -m qacr.data.prepare` and `python -m qacr.data.dedup` (steps 1-2).
2. DePlot and Qwen descriptions for all four sources (step 3; on Sol: `docs/SOL.md`, Part 2).
3. BGE encoding (step 4), then `python -m qacr.evaluate.run` for the untrained rows.
4. Long-CLIP-L encoding, fine-tuning with and without hard negatives, the fusion gates, reranking and the significance tests: `docs/FINETUNE.md`, steps 0-5. That produces every row of the table above.

All results land in `results/<name>/summary.md`, `metrics.json` (precise/fuzzy breakdown) and `per_query/*.jsonl` (input to `qacr.evaluate.significance`). Nothing is tuned on CRBench: checkpoints, gates and epochs are chosen on the ChartQA and Chart-to-Text validation splits.

## Other studies in the project

The project ran four parallel studies; their code and results stay on their own branches, and the [`main` README](https://github.com/Yash-Charde/query-aware-chart-retrieval#studies-and-branches) summarizes all of them.

| Study | Owner | Branch |
|---|---|---|
| Multi-view fusion and Long-CLIP fine-tuning (this branch) | Yash Ravindra Charde | `yash` |
| Frozen SigLIP 2 retrieval | Parneet Kaur | [`parneet`](https://github.com/Yash-Charde/query-aware-chart-retrieval/tree/parneet) |
| Data-aware reranking and gating | Nandika Taneja | [`nandika`](https://github.com/Yash-Charde/query-aware-chart-retrieval/tree/nandika) |
| Description-table gate transfer | Harshvardhan Solanki | [`harsh`](https://github.com/Yash-Charde/query-aware-chart-retrieval/tree/harsh) |

## License

The code in this repository is released under the [MIT License](LICENSE). The license covers only the code written for this project. It does not cover the datasets, pretrained models or the outputs generated from them, which keep their own licenses (below).

© 2026 Harshvardhan Solanki, Parneet Kaur, Nandika Taneja, Yash Ravindra Charde

Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.

Course instructor: Dr. Vivek Gupta.

### Third-party data and models

This repository does not redistribute any dataset or model weights; `scripts/download_data.sh` and the Hugging Face loaders fetch them from their sources. Please follow each license when you use them.

| Resource | Used for | License (as stated by the source) |
|---|---|---|
| [ChartQA](https://github.com/vis-nlp/ChartQA) | training / validation charts and questions | GPL-3.0 ([dataset card](https://huggingface.co/datasets/ahmed-masry/ChartQA)) |
| [Chart-to-Text](https://github.com/vis-nlp/Chart-to-text) (Statista, Pew) | training / validation charts and pseudo-queries | No license stated in the repository; see the source |
| [CRBench](https://huggingface.co/datasets/lutaoyan/CRBench) | test only | No license found on the dataset page; see the source |
| [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | chart descriptions | Apache-2.0 (model card) |
| [google/deplot](https://huggingface.co/google/deplot) | chart-to-table extraction | Apache-2.0 |
| [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | text embeddings | MIT |
| [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | cross-encoder reranking | Apache-2.0 |
| [zer0int/LongCLIP-L-Diffusers](https://huggingface.co/zer0int/LongCLIP-L-Diffusers) | Long-CLIP-L image/text encoder | MIT (card); original weights [BeichenZhang/LongCLIP-L](https://huggingface.co/BeichenZhang/LongCLIP-L): Apache-2.0 |
| [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | CLIP baseline | MIT ([OpenAI CLIP](https://github.com/openai/CLIP)) |
| [google/siglip2-large-patch16-384](https://huggingface.co/google/siglip2-large-patch16-384), [siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | SigLIP 2 image/text encoders | see the model cards |

Fine-tuned checkpoints derived from Long-CLIP-L (`runs/longclip_ft*`) are not published here; if you share them, the original model's license applies to them.

## Working as a team

Work on a branch per task (`git switch -c deplot-runner`), open a pull request, and let the CI workflow run the tests before merging. See `docs/TASKS.md` for the task board.
