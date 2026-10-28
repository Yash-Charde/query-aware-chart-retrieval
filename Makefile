# Shortcuts for the pipeline. Each target is one step of the README.
PY ?= python
SRC ?= chartqa
TRAIN_SOURCES = chartqa c2t_statista c2t_pew
GATES = sem_only table_only fixed global query_gate reliability_gate

.PHONY: install test data prepare dedup deplot qwen meta encode train-all eval index

install:            ## editable install with model dependencies
	pip install -e ".[models,dev]"

test:               ## unit + synthetic end-to-end tests (CPU, ~15 s)
	pytest -q

data:               ## download ChartQA, Chart-to-Text and CRBench into data/raw
	bash scripts/download_data.sh

prepare:            ## raw datasets -> data/processed/<source>/{charts,queries}.jsonl
	$(PY) -m qacr.data.prepare

dedup:              ## drop training charts that also appear in CRBench
	$(PY) -m qacr.data.dedup

deplot:             ## GPU: make deplot SRC=crbench
	$(PY) -m qacr.preprocess.deplot --source $(SRC) --skip-excluded

qwen:               ## GPU: make qwen SRC=crbench
	$(PY) -m qacr.preprocess.qwen_describe --source $(SRC) --skip-excluded

meta:               ## GPU: metadata transcription for the metadata-only baseline (CRBench)
	$(PY) -m qacr.preprocess.qwen_describe --source crbench --prompt metadata

encode:             ## GPU or CPU: make encode SRC=crbench
	$(PY) -m qacr.encode.bge --source $(SRC)

train-all:          ## train the main model and every gate baseline
	for g in $(GATES); do $(PY) -m qacr.train --set model.gate=$$g; done

eval:               ## evaluate zero-shot baselines + all checkpoints on CRBench
	$(PY) -m qacr.evaluate.run --checkpoints runs/*/best.pt

index:              ## build the FAISS index for the main model
	$(PY) -m qacr.index build --checkpoint runs/query_gate/best.pt
