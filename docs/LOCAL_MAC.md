# Local ChartQA training and CRBench evaluation

This checkout runs the group's retrieval model against local, ignored data caches. Paths in this guide are relative to the repository root. Activate a Python environment with the project dependencies before running the commands below, or set `TRAIN_PYTHON` to its Python executable.

## Available data and scope

- The imported per-chart caches contain 19,373 SmolVLM descriptions, 19,373 Gemma descriptions, and 19,373 DePlot tables. The prepared ChartQA dataset and the BGE embedding cache intersect on **16,154 charts** in its train and validation partitions. ChartQA test charts do not have the required local description and table embeddings.
- The CRBench-overlap screen excludes 100 of those 16,154 charts, leaving **16,054 eligible ChartQA charts and 21,729 eligible questions** for full-cache training. The six additional overlap flags are unencoded ChartQA test charts.
- CRBench contains **326 test queries and 21,862 candidate charts**. It supplies no training examples and does not select a checkpoint.
- The CRBench chart cache uses Qwen descriptions and DePlot tables. The local SmolVLM/Gemma runs therefore measure transfer of trained projection and gate parameters to that Qwen-input CRBench cache. They do not measure a full-corpus SmolVLM-input or Gemma-input CRBench system.

"All ChartQA embeddings" in this local protocol means every **eligible, paired ChartQA embedding in the prepared cache**. It excludes charts that overlap CRBench and charts with no usable query, description, or table vector. It does not claim that the 19,373 raw text artifacts were all used as retrieval training examples.

## Reproduce the full-cache runs

From the repository root:

```bash
export TRAIN_PYTHON=python3
export PYTHONPATH=src:.pythondeps
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python3 -m qacr.data.dedup --set 'sources.train=[chartqa]'
bash scripts/train_full_chartqa_crbench.sh smol query_gate
bash scripts/train_full_chartqa_crbench.sh gemma query_gate
```

The script sets `sources.train=[chartqa]` and `train.use_all_cached_splits=true`. Training reads every eligible ChartQA train and validation embedding, then saves the **final epoch of a fixed ten-epoch run**. It does not use ChartQA validation scores to select that checkpoint. The script then calls the group's evaluator with `--source crbench`. Its outputs are under `runs/<variant>_query_gate_all_chartqa/` and `results/<variant>_query_gate_all_chartqa_crbench/`, both ignored by Git.

To train another gate mode, replace `query_gate` with `sem_only`, `table_only`, `fixed`, `global`, or `reliability_gate`. The source and test benchmark remain the same. Run `python3 scripts/activate_local_variant.py smol` or `gemma` only when changing which descriptions are linked as the active `cache/chartqa` view; the full-cache training script reads each variant's directory directly.

The earlier local pilot used a held-out ChartQA validation partition and produced different checkpoints. Its ignored run artifacts are not evidence for the full-cache protocol above. Do not attribute the earlier pilot's scores to these new checkpoints.

## Dashboard

Run `bash scripts/run_demo.sh` from the repository root and open `http://127.0.0.1:8765`. The launcher uses an active Python environment or an available `d2l` conda environment; set `DEMO_PYTHON` for another interpreter. The demo also needs the local BGE checkpoint in `models/bge-base-en-v1.5`, CRBench images, and the CRBench embedding cache. See [DEMO.md](DEMO.md) for model choices and query restrictions.
