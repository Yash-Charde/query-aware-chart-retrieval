# Running on ASU Sol

Checked against the current Research Computing docs at https://docs.rc.asu.edu (the old Confluence wiki is no longer maintained). If anything here disagrees with those docs, the docs win; ask in #rc-support on Slack.

The commands below are for **CSE 576 course accounts** (QoS `class`), which is what `myaccounts` shows for students in the course. If you also have a research account, see the note at the end.

## Sol in one minute

| Thing | What to know |
|---|---|
| Log in | `ssh <asurite>@sol.asu.edu`, or the web portal https://sol.asu.edu → System → Sol Shell Access. Off campus, connect to the ASU VPN first if SSH fails. |
| Login node | Only for editing files and submitting jobs. Run everything else as a job. |
| Course accounts | Use `-p public -q class` on every `sbatch`/`salloc` (the job scripts already do). The `htc` and `lightwork` partitions do not accept the `class` QoS. |
| Course limits | Per job: 24 h, 4 GPUs, 32 cores, 320 GB. Per user: **2 running jobs, 10 queued jobs**, and 960 GPU-minutes across running jobs (two 1-GPU jobs of 8 h, or one of 16 h). Array tasks count as separate jobs. |
| GPUs | `-G a100:1` (A100 80 GB) or `-G 1` (any GPU). |
| Storage | `/home`: 100 GiB limit. `/scratch/$USER`: 100 TB, but files unused for 90 days are deleted. The project lives in scratch; back up results to home. |
| Python | `module load mamba/latest`, then `source activate qacr`. Never `mamba activate`, and only use `pip` inside an activated environment. vLLM is never pip-installed: it runs from RC's shared Apptainer image. |

Every step of the pipeline is resumable: if a job ends with `TIMEOUT`, submit the same command again and it continues where it stopped.

## 1. Log in and check your account

```bash
ssh <asurite>@sol.asu.edu
myaccounts                                            # QoS "class" = course account
sacctmgr -n show assoc user=$USER format=account%40   # full account names (myaccounts cuts them off)
```

Jobs are charged to your default account. If that isn't the CSE 576 one, add `-A <full account name>` to every `sbatch`/`salloc`.

## 2. Put the code in scratch

```bash
mkdir -p /scratch/$USER && cd /scratch/$USER
git clone https://github.com/<your-username>/query-aware-chart-retrieval.git
cd query-aware-chart-retrieval
mkdir -p logs       # Slurm will not create the log folder for you
```

Every later command is run from this folder.

## 3. Create the Python environment (once)

```bash
salloc -p public -q class -t 0-3 -c 4          # interactive CPU session; wait for the prompt to change
bash scripts/sol_setup.sh                      # mamba env "qacr" + torch + this package
exit                                           # leave the session (frees one of your 2 job slots)
```

## 4. Check the GPU and run the tests

```bash
salloc -p public -q class -t 0-1 -G a100:1 -c 4
source scripts/sol_env.sh
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                                      # expect: 26 passed
exit
```

If the second line prints `False`: look at "CUDA Version" in the top right of `nvidia-smi`. Reinstall torch for an equal or older CUDA, e.g. `TORCH_CUDA=cu124 bash scripts/sol_setup.sh` in a CPU session like step 3.

## 5. Download data and models (once)

```bash
salloc -p public -q class -t 0-8 -c 4
bash scripts/download_data.sh            # ChartQA, Chart-to-Text, CRBench → data/raw
bash scripts/sol_download_models.sh      # DePlot, BGE, Qwen2.5-VL-7B → /scratch/$USER/hf_cache
python -m qacr.data.crbench --inspect    # expect: 21,862 charts, 195 precise + 131 fuzzy queries, 247 groups
exit
```

If a download fails with a network error inside the session, ask in #rc-support whether compute nodes can reach GitHub and Hugging Face.

CRBench needs no configuration: step 6 extracts its images from the `.arrow` files and links every query to its chart and its 5-chart look-alike group.

## 6. Prepare the data and remove the CRBench overlap (CPU job)

```bash
sbatch -J qacr-prep -p public -q class -t 0-2 -c 4 --mem=16G -o logs/%x_%j.out \
  --wrap "source scripts/sol_env.sh && python -m qacr.data.prepare && python -m qacr.data.dedup"
squeue --me                               # wait until it disappears
cat logs/qacr-prep_*.out                  # chart/query counts and how many charts were excluded
```

## 7. Time a small run before the big one

DePlot runs inside our Python environment. Qwen runs through a vLLM server started from Sol's shared Apptainer image, the way [docs.rc.asu.edu/vllm](https://docs.rc.asu.edu/vllm) prescribes (vLLM must not be pip-installed on Sol). `scripts/sol_qwen_server.sbatch` starts the server, waits until it is ready, sends the charts, and stops it.

```bash
QACR_ARGS="--limit 200" sbatch --export=ALL,STEP=deplot,SOURCE=chartqa --array=0 scripts/sol_gpu_job.sbatch
QACR_ARGS="--limit 200" sbatch --export=ALL,SOURCE=chartqa --array=0 scripts/sol_qwen_server.sbatch
tail -f logs/qacr-gpu_*.out logs/qacr-qwen_*.out      # Ctrl-C to stop watching
```

For DePlot, the progress bar shows batches per second; multiply by 16 for charts per second. For Qwen, each bar step is 128 charts. Loading Qwen takes a few minutes the first time; if the server fails, its log is `logs/vllm_<jobid>_<task>.log`. Also read a few outputs in `cache/chartqa/` to check they make sense. The 200 finished charts are kept.

Each GPU job runs for up to 8 h. Pick the number of shards so that each finishes in under ~7.5 h: `shards ≈ charts ÷ (charts per second × 27,000)`. Only two run at a time, so the total wall time for a source is about `charts ÷ (charts per second × 2)`. To iterate faster while developing, use the 3B model: add `QWEN_MODEL=Qwen/Qwen2.5-VL-3B-Instruct` to `--export` (download it first with `QWEN=Qwen/Qwen2.5-VL-3B-Instruct bash scripts/sol_download_models.sh`).

If the job says the vLLM image is missing, RC has updated it: look up the current path on docs.rc.asu.edu/vllm and pass it as `VLLM_SIF=/path/to/image.sif` in `--export`.

## 8. Full DePlot and Qwen runs

Because of the 10-queued-job limit, submit **one source and one step at a time**, and wait for it to finish before the next:

```bash
sbatch --export=ALL,STEP=deplot,SOURCE=chartqa --array=0-3%2 scripts/sol_gpu_job.sbatch
# when it is done (squeue --me is empty):
sbatch --export=ALL,SOURCE=chartqa --array=0-3%2 scripts/sol_qwen_server.sbatch
```

Then do the same for `crbench`, `c2t_statista` and `c2t_pew`, using the shard counts from step 7. Finally, run the metadata transcription for the metadata baseline: `sbatch --export=ALL,SOURCE=crbench,PROMPT=metadata --array=0-1%2 scripts/sol_qwen_server.sbatch`.

Keep the same `--array` size when you resubmit a source. The shard number decides which charts a task owns.

Keeping an eye on things:

```bash
squeue --me                                      # what is queued or running
sacct -X --starttime today                       # finished jobs; TIMEOUT means resubmit
wc -l cache/*/deplot*.jsonl cache/*/qwen_describe*.jsonl   # progress in charts
grep -c '"error"' cache/*/deplot*.jsonl          # failed images (retried on resubmit)
```

## 9. Encode with BGE

```bash
sbatch scripts/sol_run.sbatch bash -c 'for s in chartqa c2t_statista c2t_pew crbench; do python -m qacr.encode.bge --source $s; done'
```

## 10. First results: zero-shot baselines and DePlot quality

```bash
sbatch scripts/sol_run.sbatch bash -c 'python -m qacr.evaluate.run && python -m qacr.evaluate.deplot_quality --source chartqa --split val'
cat results/crbench/summary.md
```

Optional, the CLIP image-text baseline (download the model once in a CPU session with `MODELS=openai/clip-vit-large-patch14 bash scripts/sol_download_models.sh`):

```bash
sbatch scripts/sol_run.sbatch bash -c 'python -m qacr.encode.clip --source crbench && python -m qacr.evaluate.run --methods zs_desc zs_clip zs_clip_desc rrf_clip_desc --name crbench_clip'
cat results/crbench_clip/summary.md
```

Optional, the training-free upgrades (view fusion and cross-encoder reranking; download the reranker once with `MODELS=BAAI/bge-reranker-v2-m3 bash scripts/sol_download_models.sh`):

```bash
sbatch scripts/sol_run.sbatch python -m qacr.evaluate.run --name crbench_rerank \
  --methods zs_desc fuse_desc_meta rerank_zs_desc rerank_fuse_desc_meta
cat results/crbench_rerank/summary.md
```

Fine-tuning Long-CLIP-L (ChartFinder's model) with and without hard negatives, and the query-aware fusion gate: see [FINETUNE.md](FINETUNE.md).

## 11. Train every model and evaluate

```bash
sbatch scripts/sol_run.sbatch make train-all                                        # 6 models
sbatch scripts/sol_run.sbatch python -m qacr.evaluate.run --checkpoints runs/*/best.pt
cat results/crbench/summary.md
```

You can chain jobs so evaluation starts only after training succeeds: `sbatch --dependency=afterok:<train_job_id> ...`.

## 12. Back up

`/scratch` deletes files that go 90 days without being used. Code is safe on GitHub; copy the results:

```bash
rsync -a runs results data/processed/dedup_report.json ~/qacr_backup/
```

## Option: the free RC LLM API instead of GPU jobs

Research Computing runs a free, OpenAI-compatible API (`https://openai.rc.asu.edu/v1`) that accepts images in the prompt and works on or off campus without the VPN. If it serves a suitable vision model, it can write the descriptions without using your GPU limits.

1. Create a key in the [Voyager portal](https://voyager.rc.asu.edu) (Profile → Keys; the portal needs the ASU network or VPN).
2. Store it without leaving it in your shell history: `read -rs OPENAI_API_KEY; export OPENAI_API_KEY`.
3. See which models accept images: `curl -s https://openai.rc.asu.edu/v1/models -H "Authorization: Bearer $OPENAI_API_KEY" | python -m json.tool | grep -B3 -A3 '"supports_vision": true'`
4. Run the descriptions from a CPU job (or even your laptop), with a modest number of parallel requests because the API is shared:

   ```bash
   python -m qacr.preprocess.qwen_describe --source chartqa --limit 50 \
     --set qwen.backend=server qwen.server_url=https://openai.rc.asu.edu/v1 \
           qwen.server_model=<model id from step 3> qwen.concurrency=4
   ```

Only use this for the main run if the model is Qwen2.5-VL-7B (the model in your proposal). A different model changes the method, so agree on it as a team and say so in the report. Busy-model and per-minute token limits are retried automatically; see "Limits and errors" in the RC API docs.

## Sharing the GPU work across the team

Each teammate has their own 2-running-job limit, so four people can process charts four times as fast. Shards are written to separate files, so the results can be merged by copying.

1. One person (the "main" repo) finishes steps 1-6. Every teammate does steps 1-5 in their own scratch, then copies the main person's `data/processed/` folder, so everyone has identical chart lists.
2. Agree on a total shard count, say 8, and split the shard numbers. Always pass the total as `NUM_SHARDS` when you only run part of the range:

   ```bash
   # teammate A
   sbatch --export=ALL,SOURCE=c2t_statista,NUM_SHARDS=8 --array=0-1 scripts/sol_qwen_server.sbatch
   # teammate B
   sbatch --export=ALL,SOURCE=c2t_statista,NUM_SHARDS=8 --array=2-3 scripts/sol_qwen_server.sbatch
   ```

3. Send the finished shard files to the main person, following the Sol docs' file-sharing steps (the receiver opens a folder in their scratch for a while, the sender copies, the receiver closes it again):

   ```bash
   # main person (receiver): open a drop folder
   mkdir -p /scratch/$USER/qacr_inbox && chmod o+rwx /scratch/$USER/qacr_inbox && chmod o+x /scratch/$USER
   # teammate (sender)
   cp cache/c2t_statista/qwen_describe.shard{2,3}.jsonl /scratch/<main-asurite>/qacr_inbox/
   # main person: move the files into place, then close the folder again
   mv /scratch/$USER/qacr_inbox/*.jsonl cache/c2t_statista/ && chmod o-rwx /scratch/$USER/qacr_inbox
   ```

   Re-running a step afterwards skips everything already done, which is a quick way to check nothing is missing.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `invalid qos specification` or `Invalid account` | Course accounts need `-p public -q class` (not `htc` or `lightwork`); add `-A <account>` if your default account isn't CSE 576. |
| `QOSMaxSubmitJobPerUserLimit` | More than 10 jobs queued; array tasks count separately. Wait, or submit a smaller `--array`. |
| Job pending with reason `QOSMaxJobsPerUserLimit` or `QOSGrpGRESRunMinutes` | Your 2-running-job or 960-GPU-minute limit is in use; it starts when another job ends. |
| Job pending for a long time | `squeue --me` shows the reason. `-G 1` (any GPU) instead of `a100:1` can help. |
| `CUDA out of memory` | DePlot: `QACR_ARGS="--set deplot.batch_size=8"`. Qwen server: check `logs/vllm_*.log`; RC's vLLM troubleshooting suggests adding `--enforce-eager` or lowering `--max-model-len`. |
| `vLLM image ... not found` | RC updated the shared image: find the current path on docs.rc.asu.edu/vllm and pass `VLLM_SIF=...` in `--export`. |
| `Disk quota exceeded` | Something is writing to `/home`: check that `HF_HOME` points to scratch (`source scripts/sol_env.sh`) and that the repo is in `/scratch/$USER`. |
| Job ended with `TIMEOUT` | Submit the same command again; it resumes. |

## Research (public) accounts

If you have a research account instead, `htc` (4 h, never preempted) usually starts faster. Command-line options override the script defaults: `sbatch -p htc -q public -t 0-4 ...`. Use `-p lightwork -q public` for the setup and download sessions.
