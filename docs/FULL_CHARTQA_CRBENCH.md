# Full-cache ChartQA training, CRBench testing

The local SmolVLM and Gemma query-gate runs use the group's retrieval code and **all 16,054 eligible ChartQA charts with paired embeddings**. The 21,729 eligible ChartQA questions cover the available train and validation partitions. One hundred charts with CRBench overlap were excluded before training. The remaining ChartQA test charts do not have the required local description and table embeddings, so they were not represented as training examples.

Each variant used the same 10-epoch configuration, source restriction `sources.train=[chartqa]`, and `train.use_all_cached_splits=true`. The checkpoint is the **final epoch**; ChartQA validation results were not used for selection. CRBench was evaluated afterward, using 326 queries against 21,862 charts. The exact commands are in [LOCAL_MAC.md](LOCAL_MAC.md), and the machine-readable CRBench values are in [full_chartqa_crbench_metrics.json](full_chartqa_crbench_metrics.json).

| CRBench method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen description, zero-shot | 50.6 | 81.6 | 87.4 | 64.0 | 69.3 | 84.7 |
| SmolVLM-trained query gate, full ChartQA cache | 12.9 | 25.5 | 33.7 | 19.4 | 22.0 | 62.0 |
| Gemma-trained query gate, full ChartQA cache | 17.5 | 45.4 | 53.7 | 29.8 | 34.6 | 72.7 |

All values are percentages. These trained gates transfer poorly to the available CRBench cache. That cache contains **Qwen** chart descriptions and DePlot tables, not full-corpus SmolVLM or Gemma descriptions. The comparison therefore measures transfer of the learned projection and gate to a different description source; it does not measure each model's end-to-end chart-description retrieval on CRBench. The baseline is stronger than either gate under these test inputs. These are CRBench results only; no ChartQA retrieval score is used as a test result.

Older local pilot checkpoints used a held-out ChartQA validation partition. They remain available in ignored local `runs/` files and are labeled as historical pilots in the dashboard. Their result document and JSON were moved to ignored `results/local_pilot_archive/` on the development Mac; they are excluded from this branch's current report because they follow a different selection protocol.
