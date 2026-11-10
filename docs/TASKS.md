# Task board

Organized by the phases in Table 1 of the proposal. Put a name next to each task and tick it off in a pull request.

A split that keeps all four people busy in parallel:

| Role | Owns |
|---|---|
| Data | loaders, CRBench adapter, dedup, query-type annotation |
| Tables | DePlot pass, reliability features, DePlot error analysis |
| Descriptions | Qwen pass (the biggest GPU job), prompt checks, hallucination spot-checks |
| Model | BGE encoding, training, evaluation, significance tests |

## Phase 1: data and preprocessing (2 weeks)

- [ ] Everyone: set up the environment, run `make test` (owner: all)
- [ ] Download the datasets; `python -m qacr.data.crbench --inspect` should show 21,862 charts and 326 queries (owner: ___)
- [ ] `python -m qacr.data.prepare`; check the counts against the README table (owner: ___)
- [ ] `python -m qacr.data.dedup`; record how many training charts overlap with CRBench (owner: ___)
- [ ] DePlot on 50 charts per source; eyeball the tables; then the full run (owner: ___)
- [ ] Qwen on 50 charts per source; read 20 descriptions for errors; then the full run with vLLM (owner: ___)
- [ ] Qwen `--prompt metadata` on CRBench for the metadata baseline (owner: ___)
- [ ] Everyone: set up Sol by following `docs/SOL.md` steps 1–5 (course accounts: `-p public -q class`) (owner: all)
- [ ] Agree on shard counts and split DePlot/Qwen shards across the four accounts (owner: ___)

## Phase 2: baselines (2 weeks)

- [ ] BGE-encode every source (owner: ___)
- [ ] Zero-shot baselines on CRBench: `python -m qacr.evaluate.run` (owner: ___)
- [ ] DePlot error rate on ChartQA val: `python -m qacr.evaluate.deplot_quality` (owner: ___)
- [ ] Train `sem_only`, `table_only`, `fixed`, `global` (owner: ___)
- [ ] Two people label the 326 CRBench query types; compute kappa; resolve disagreements (owner: ___ + ___)

## Phase 3: model (3 weeks)

- [ ] Train `query_gate`; check that α differs by query type in `log.jsonl` and `metrics.json` (owner: ___)
- [ ] Tune lr, `aux_weight`, `proj_dim`, hard-negative settings on validation MRR only (owner: ___)
- [ ] Train `reliability_gate` (RQ4) (owner: ___)
- [ ] Gold-table upper bound on ChartQA test (see README) (owner: ___)
- [ ] 3 seeds for the main comparisons (owner: ___)

## Phase 4: evaluation and analysis (2 weeks)

- [ ] Final CRBench table: overall, precise vs fuzzy, per query type (owner: ___)
- [ ] Paired bootstrap: `query_gate` vs `global` and vs `fixed` (owner: ___)
- [ ] Compare with ChartFinder's reported CRBench numbers (owner: ___)
- [ ] Error analysis: 30 failures; was it DePlot, Qwen, or the gate? (owner: ___)
- [ ] Efficiency: preprocessing GPU-hours, index size, query latency (owner: ___)

## Phase 5: report (1 week)

- [ ] Write-up, figures (α by query type, metrics table), limitations (owner: all)
