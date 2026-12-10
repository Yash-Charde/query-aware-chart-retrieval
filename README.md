# Query-Aware Efficient Chart Retrieval

CSE 576 group project at Arizona State University.

## Final official-query CRBench reevaluation

The final report comparison uses the group's unchanged `develop` training and evaluation code at commit `596e719`. Its trainable SmolVLM and Gemma variants use only questions supplied with ChartQA's official augmented split: 20,772 training questions and 957 validation questions after CRBench-overlap exclusions. Final evaluation uses all 326 official CRBench queries against 21,862 charts. No generated search questions or Statista/Pew pseudo-queries enter this comparison.

| CRBench method | R@1 | nDCG@10 |
|---|---:|---:|
| Qwen description baseline | 50.6 | 69.3 |
| SmolVLM-trained semantic-only head | 47.2 | 66.5 |
| SmolVLM-trained query gate | 12.0 | 21.1 |
| Gemma-trained semantic-only head | 40.2 | 62.4 |
| Gemma-trained query gate | 19.9 | 36.9 |
| Frozen SigLIP2 + Qwen description | 60.1 | 78.5 |
| Qwen description + cross-encoder rerank | 68.7 | 85.3 |

All values are percentages. The CRBench cache contains **Qwen descriptions**; the SmolVLM/Gemma gate rows measure transfer of models trained with those description sources to Qwen test inputs. They are not full-corpus SmolVLM/Gemma-description results. See the [full final report](docs/OFFICIAL_QUERY_CRBENCH.md) for R@5, R@10, MRR, group top-1, every gate mode, protocol details, the [report-ready LaTeX table](docs/official_query_crbench/comparison_table.tex), and [per-query outputs](docs/official_query_crbench/per_query/).

## Earlier full-cache local experiment (different protocol)

This branch trains the retrieval model's **projection heads and query gate** with every eligible paired ChartQA embedding in the local cache: **16,054 charts and 21,729 questions** after removing 100 charts that overlap CRBench. It uses a fixed 10-epoch run and saves the final epoch. **CRBench is used only afterward for testing**: 326 queries are ranked against 21,862 charts. The SmolVLM and Gemma variants differ in the descriptions used during training.

The CRBench cache available for this run contains **Qwen chart descriptions** and DePlot tables. The scores below therefore measure how the trained heads and gate transfer to those test inputs; they are not full-corpus SmolVLM- or Gemma-description results. Only CRBench scores are reported here.

| CRBench method | R@1 | R@5 | R@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| Qwen description baseline | 50.6 | 81.6 | 87.4 | 69.3 |
| SmolVLM-trained query gate | 12.9 | 25.5 | 33.7 | 22.0 |
| Gemma-trained query gate | 17.5 | 45.4 | 53.7 | 34.6 |

All values are percentages. The [full CRBench report](docs/FULL_CHARTQA_CRBENCH.md) includes MRR, group top-1, limitations, and the exact data coverage. The [local run guide](docs/LOCAL_MAC.md) gives the reproducible commands; the core training and test steps are:

```bash
bash scripts/train_full_chartqa_crbench.sh smol query_gate
bash scripts/train_full_chartqa_crbench.sh gemma query_gate
```

## Shared project architecture

Given a natural-language question, retrieve the chart that answers it from a large collection. Every chart is seen through two views: a **semantic description** written by Qwen2.5-VL-7B and a **data table** extracted by DePlot. Both, and the query, are encoded with frozen BGE-base-en-v1.5 and small trained projection heads. A **gate** learns, from the query alone, how much to trust each view:

```
S(q, c) = α(q) · cos(z_q, z_sem) + (1 − α(q)) · cos(z_q, z_table)
```

We expect α to lean on the table for precise questions ("revenue in 2022?") and on the description for broad ones ("a slow recovery"). Evaluation is on CRBench (21,862 charts, 326 queries).

```mermaid
flowchart LR
  subgraph offline["Offline, once per chart"]
    img[Chart image] --> deplot[DePlot] --> tab[Table text] --> bge1[BGE]
    img --> qwen[Qwen2.5-VL] --> desc[Description] --> bge2[BGE]
    bge1 --> ht[table head] --> zt[z_table]
    bge2 --> hs[semantic head] --> zs[z_sem]
    zs --> idx[(FAISS index<br/>z_sem ; z_table)]
    zt --> idx
  end
  subgraph online["Online, per question"]
    q[Question] --> bge3[BGE] --> qh[query head] --> zq[z_q]
    bge3 --> gate[gate] --> a["α, 1 − α"]
    zq --> qv["α·z_q ; (1−α)·z_q"]
    a --> qv
    qv --> search[inner-product search]
    idx --> search --> top[Top-K charts]
  end
```

## Repository layout

```
configs/default.yaml       every setting; override with --set key=value
scripts/                   dataset download, ASU Sol setup and SLURM jobs (see docs/SOL.md)
src/qacr/
  data/                    loaders → data/processed/<source>/{charts,queries}.jsonl, CRBench-overlap check
  preprocess/              DePlot and Qwen passes (resumable, shardable), table parsing, reliability features
  encode/bge.py            frozen BGE → cache/<source>/emb/*.npy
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

For the local Mac presentation dashboard, see [docs/DEMO.md](docs/DEMO.md).

```bash
conda create -n qacr python=3.11 -y && conda activate qacr
pip install torch                        # pick the build for your machine from pytorch.org
pip install -e ".[models,dev]"
make test                                # 26 tests should pass
```

## Running the pipeline

This section documents the shared repository's default ChartQA and Chart-to-Text workflow. The full-cache ChartQA run used for this branch's CRBench results is documented above and in [docs/LOCAL_MAC.md](docs/LOCAL_MAC.md).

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

**Compute.** That's about 83k charts. Qwen-7B is the expensive part: at roughly 1–2 s per chart on one A100 with plain transformers, it comes to tens of GPU-hours. For the full run, use `--set qwen.backend=server` with any OpenAI-compatible vLLM server (on Sol: `scripts/sol_qwen_server.sbatch`, which uses RC's shared vLLM container), and `qwen.model=Qwen/Qwen2.5-VL-3B-Instruct` while developing. DePlot is much cheaper.

### 4. Encode with frozen BGE

```bash
python -m qacr.encode.bge --source chartqa      # repeat per source
```

### 5. First results: zero-shot baselines and DePlot quality

```bash
python -m qacr.evaluate.run                                   # zs_desc, zs_table, zs_equal, zs_meta, bm25_meta, rrf
python -m qacr.evaluate.deplot_quality --source chartqa --split val
```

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
| RQ1: does a learned per-query weight help? | `query_gate` vs `sem_only`, `table_only`, `fixed`, `global`, zero-shot, RRF | steps 5–7 |
| RQ2: visually similar distractors | `group top1`: the correct chart vs its 4 look-alikes in each CRBench group (chance 20%); per-query-type results; α by type | step 7, `summary.md` / `metrics.json` |
| RQ3: transfer to BI charts | validation MRR (ChartQA/Chart-to-Text) vs CRBench | `log.jsonl` vs step 7 |
| RQ4: reliability-aware gate | `reliability_gate` vs `query_gate`; DePlot error rate; gold-table upper bound | below |

Gold-table upper bound (how much DePlot's mistakes cost): `python -m qacr.encode.bge --source chartqa --fields gold_table`, then evaluate on ChartQA test with `--source chartqa --split test --set table_field=gold_table` and compare with the same command without the override.

## Design decisions worth stating in the report

1. **CRBench is used only for testing.** Section 3.1 of the proposal lists it in the training corpus, but training on it would leak the test set. The default group protocol selects checkpoints on ChartQA and Chart-to-Text validation splits. The local full-cache ChartQA protocol trains on every eligible cached ChartQA embedding and saves the fixed final epoch; see [the local run guide](docs/LOCAL_MAC.md).
2. **Overlap is removed.** CRBench reuses Statista and Pew charts, which also appear in ChartQA and Chart-to-Text. `qacr.data.dedup` drops near-identical images (perceptual hash) and identical titles from training.
3. **"Separate" table encoder.** While BGE is frozen, a separate copy gives the same vectors as the shared one, so each text is encoded once. The branches differ through their own projection heads. Fine-tuning BGE (e.g. LoRA) would be the next step if the heads plateau.
4. **Head initialization.** All three heads start from the same orthogonal projection, so the untrained model scores like zero-shot BGE. In testing, randomly initialized heads started far below zero-shot and barely recovered.
5. **Single-index search.** For query-only gates, `[α·a₁·z_q ; (1−α)·a₂·z_q] · [z_sem ; z_table]` reproduces the fused score up to a per-query constant, so one FAISS search gives the exact ranking (checked in `tests/test_model.py`). The reliability gate depends on the chart, so it is scored by brute force; at ~22k charts that is still fast.
6. **Chart-to-Text pseudo-queries.** Statista uses the first caption sentence. Pew captions are article paragraphs whose first sentence is often unrelated to the chart, so Pew uses titles from `metadata.csv`. Garbled OCR-like titles are filtered out, which drops about 2k Pew queries; those charts stay in the pool as retrieval candidates.
7. **Training details.** The loss is a multi-positive InfoNCE on the fused score plus per-branch losses, so neither head is starved when the gate leans one way. Batches mix sources in fixed proportions, so the gate can't simply learn which dataset a query came from. Hard negatives are re-mined from the current model each epoch.

## Working as a team

Work on a branch per task (`git switch -c deplot-runner`), open a pull request, and let the CI workflow run the tests before merging. See `docs/TASKS.md` for the task board.
