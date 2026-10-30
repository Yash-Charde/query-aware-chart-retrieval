# Running on ASU Sol

Checked against the current Research Computing docs at https://docs.rc.asu.edu (the old Confluence wiki is no longer maintained). If anything here disagrees with those docs, the docs win; ask in #rc-support on Slack.

## Sol in one minute

| Thing | What to know |
|---|---|
| Log in | `ssh <asurite>@sol.asu.edu`, or the web portal https://sol.asu.edu → System → Sol Shell Access. Off campus, connect to the ASU VPN first if SSH fails. |
| Login node | Only for editing files and submitting jobs. Run everything else as a job. |
| `lightwork` partition | Light interactive work: creating environments, downloads, file operations (≤ 8 cores, ≤ 24 h). |
| `htc` partition | Default; jobs up to **4 h**, CPU or GPU, never preempted, usually starts soonest. Our GPU jobs use it. |
| `public` partition | Jobs up to 7 days. |
| GPUs | `-G a100:1` (A100 80 GB, the most common GPU on Sol) or `-G 1` (any GPU). |
| Course accounts | If `myaccounts` shows a `class_...` account, add `-p public -q class` to every `sbatch`/`salloc`: max 24 h per job, 2 running jobs, 960 GPU-minutes across your running jobs. |
| Storage | `/home`: 100 GiB limit. `/scratch/$USER`: 100 TB, but files unused for 90 days are deleted. The project lives in scratch; back up results to home. |
| Python | `module load mamba/latest`, then `source activate qacr`. Never `mamba activate`, and only use `pip` inside an activated environment. |

Our job scripts make every job resumable: if a 4-hour `htc` job runs out of time, submit it again and it continues where it stopped.

## 1. Log in and check your account

```bash
ssh <asurite>@sol.asu.edu
myaccounts          # research (public) or course (class) access?
```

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
salloc -p lightwork -q public -t 0-4 -c 4      # interactive session on a lightwork node
bash scripts/sol_setup.sh                      # mamba env "qacr" + torch + this package
exit                                           # leave the session
```

## 4. Check the GPU and run the tests

```bash
salloc -p htc -q public -t 0-1 -G a100:1 -c 4         # course account: -p public -q class
source scripts/sol_env.sh
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
pytest -q                                              # expect: 26 passed
exit
```

If the second line prints `False`: look at "CUDA Version" in the top right of `nvidia-smi`. Reinstall torch for an equal or older CUDA, e.g. `TORCH_CUDA=cu124 bash scripts/sol_setup.sh` in a lightwork session.

## 5. Download data and models (once)

```bash
salloc -p lightwork -q public -t 0-8 -c 4
bash scripts/download_data.sh            # ChartQA, Chart-to-Text, CRBench → data/raw
bash scripts/sol_download_models.sh      # DePlot, BGE, Qwen2.5-VL-7B → /scratch/$USER/hf_cache
python -m qacr.data.crbench --inspect    # shows CRBench's files and fields
exit
```

Fill in `data.crbench.*` in `configs/default.yaml` (`nano configs/default.yaml`) from what `--inspect` printed.

## 6. Prepare the data and remove the CRBench overlap (CPU jobs)

```bash
sbatch -J qacr-prep -p htc -q public -t 0-2 -c 4 --mem=16G -o logs/%x_%j.out \
  --wrap "source scripts/sol_env.sh && python -m qacr.data.prepare && python -m qacr.data.dedup"
squeue --me                               # wait until it disappears
cat logs/qacr-prep_*.out                  # chart/query counts and how many charts were excluded
```

## 7. Time a small run before the big one

```bash
QACR_ARGS="--limit 200" sbatch --export=ALL,STEP=deplot,SOURCE=chartqa --array=0 scripts/sol_gpu_job.sbatch
QACR_ARGS="--limit 200" sbatch --export=ALL,STEP=qwen,SOURCE=chartqa   --array=0 scripts/sol_gpu_job.sbatch
tail -f logs/qacr-gpu_*.out               # Ctrl-C to stop watching
```

The progress bar shows batches per second; multiply by the batch size (DePlot 16, Qwen 8) for charts per second. Also read a few outputs in `cache/chartqa/` to check they make sense. The 200 finished charts are kept.

Pick the number of shards so that each one finishes in under ~3.5 h: `shards ≈ charts ÷ (charts per second × 12,600)`. If Qwen is slow, set up the vLLM environment (`VLLM=1 bash scripts/sol_setup.sh` in a lightwork session) and add `QACR_ENV=qacr-vllm` and `QACR_ARGS="--set qwen.backend=vllm"`.

## 8. Full DePlot and Qwen runs

```bash
for SRC in chartqa crbench c2t_statista c2t_pew; do
  sbatch --export=ALL,STEP=deplot,SOURCE=$SRC --array=0-3 scripts/sol_gpu_job.sbatch
  sbatch --export=ALL,STEP=qwen,SOURCE=$SRC   --array=0-7 scripts/sol_gpu_job.sbatch   # adjust from step 7
done
sbatch --export=ALL,STEP=qwen_meta,SOURCE=crbench --array=0-1 scripts/sol_gpu_job.sbatch  # metadata baseline
```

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

## Troubleshooting

| Symptom | Fix |
|---|---|
| Job pending for a long time | `squeue --me` shows the reason. `htc` usually starts fastest; `-G 1` (any GPU) instead of `a100:1` can help. |
| `CUDA out of memory` | Lower the batch size: `QACR_ARGS="--set qwen.batch_size=4"`. |
| `Disk quota exceeded` | Something is writing to `/home`: check that `HF_HOME` points to scratch (`source scripts/sol_env.sh`) and that the repo is in `/scratch/$USER`. |
| Job ended with `TIMEOUT` | Normal on `htc`; submit the same command again and it resumes. |
| `invalid qos specification` | Course accounts need `-p public -q class`; `htc` only accepts `public` and `debug`. |
