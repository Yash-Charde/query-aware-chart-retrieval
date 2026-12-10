# Official-query CRBench reevaluation

The machine-readable comparison is in [`metrics.csv`](official_query_crbench/metrics.csv) and [`metrics.json`](official_query_crbench/metrics.json); values there are fractions, while the tables below show percentages. [`protocol.json`](official_query_crbench/protocol.json) records the run settings, and [`per_query/`](official_query_crbench/per_query/) contains all 326 CRBench query records for each of the 26 methods.

## Protocol and provenance

- **Evaluation code:** unchanged group `develop` snapshot at commit `596e7199957b246f17bc9ad1ae282c543984170c`. An unchanged archive of that commit was used for the run. SHA-256 checks of `src/qacr/train.py` and `src/qacr/evaluate/run.py` matched the Git objects exactly. No local retrieval or evaluation implementation was used.
- **Final evaluation:** all 326 official CRBench questions (195 precise, 131 fuzzy) against all 21,862 CRBench charts. The processed question text was checked against the official `precise.json` and `fuzzy.json`: all 326 match exactly. Every reported per-query result has exactly those 326 IDs.
- **Gate training:** the repository's ten-epoch `qacr.train` with `sources.train=[chartqa]`, its default hard-negative mining, and best-checkpoint selection by ChartQA validation MRR. Only the official ChartQA *augmented* questions provided with the dataset were used. After CRBench-overlap exclusions, 20,772 training questions over 15,376 charts and 957 validation questions over 678 charts remained. No CRBench question was used in training or checkpoint selection.
- **Inputs:** existing BGE, DePlot, SmolVLM, Gemma, frozen LongCLIP-L, and frozen SigLIP2-Large/384 caches were reused. The CRBench cache contains Qwen-generated chart descriptions. These descriptions are chart representations, not generated search questions. All evaluated image and BGE vectors have full coverage of the 326 questions and 21,862 charts.
- **Excluded training sources:** Statista and Pew captions/titles are not official questions. Generated precise/fuzzy search queries and generated insights were not used in these gate runs. Previously fine-tuned LongCLIP checkpoints were excluded because their training used additional text types and sources outside this restricted protocol.

## Frozen methods and fixed fusion

All values are percentages. MRR is evaluated to depth 100. Group top-1 is ranking within each CRBench look-alike group. The full metrics are in [`metrics.json`](official_query_crbench/metrics.json), with per-query outputs in [`per_query/`](official_query_crbench/per_query/).

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen description + BGE | 50.6 | 81.6 | 87.4 | 64.0 | 69.3 | 84.7 |
| DePlot table + BGE | 5.5 | 12.3 | 17.8 | 9.5 | 10.8 | 36.5 |
| Description/table raw 50/50 | 20.2 | 46.3 | 60.4 | 32.8 | 38.4 | 73.3 |
| Title/axis metadata + BGE | 37.4 | 70.9 | 83.1 | 52.7 | 59.5 | 83.7 |
| BM25 over metadata | 24.2 | 51.5 | 59.5 | 36.6 | 41.5 | 69.9 |
| Reciprocal-rank fusion: description + table | 12.0 | 26.1 | 38.7 | 22.0 | 23.7 | 73.0 |
| Frozen LongCLIP-L image | 41.1 | 69.9 | 78.8 | 54.8 | 60.0 | 79.1 |
| Frozen LongCLIP-L + description, z-scored 50/50 | 53.7 | 84.7 | 93.9 | 67.8 | 73.9 | 87.1 |
| Reciprocal-rank fusion: LongCLIP-L + description | 47.9 | 79.8 | 89.9 | 62.8 | 69.0 | 82.2 |
| Frozen SigLIP2-Large/384 image | 50.0 | 77.0 | 87.4 | 62.4 | 67.9 | 82.2 |
| Frozen SigLIP2-Large/384 + description, z-scored 50/50 | **60.1** | **90.5** | **96.0** | **73.0** | **78.5** | **86.2** |
| Reciprocal-rank fusion: SigLIP2-Large/384 + description | 54.6 | 86.8 | 96.0 | 69.3 | 75.6 | 84.4 |
| Three-view equal fusion: description + table + LongCLIP-L | 32.8 | 68.7 | 78.8 | 48.6 | 55.2 | 79.1 |

Using the repository's paired bootstrap over all 326 queries, SigLIP2 plus description improves nDCG@10 over description alone by **9.21 points**, 95% CI **[6.58, 11.96]**, one-sided p < 0.0001. LongCLIP-L plus description improves by **4.64 points**, 95% CI **[1.72, 7.72]**, p = 0.0011.

## Cross-encoder reranking

The unmodified `develop` evaluator reranked each official CRBench question's top 100 description-retrieval candidates using `BAAI/bge-reranker-v2-m3` on an Apple GPU. It scored 33,333 query–chart pairs, including look-alike-group candidates. Its metrics and per-query output are included with the other methods in this report.

| Method | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| Description + cross-encoder rerank, top 100 | **68.7** | **95.4** | **98.2** | **81.1** | **85.3** | **93.6** |

Its nDCG@10 gain over the description-only baseline is **16.07 points**, 95% paired-bootstrap CI **[12.66, 19.57]**, one-sided p < 0.0001. The current `develop` README reports 69.0 R@1 and 85.4 nDCG@10 for the same named method; this local rerun is lower by one top-1 query and 0.1 nDCG point. The precise-query R@1 is 77.4 and nDCG@10 is 90.2; the fuzzy-query values are 55.7 and 78.1. The exact cause of the small difference from the earlier README run was not established, so use the measured values above when describing this rerun.

## ChartQA-trained two-view gates, tested on CRBench

These are newly trained with the `develop` code under the official-question restriction. The models differ only in the training description cache (SmolVLM versus Gemma 3 12B). Each score below is a **CRBench test score**. Full metrics and per-query outputs are linked above.

| Training description and gate | R@1 | R@5 | R@10 | MRR | nDCG@10 | Group top-1 |
|---|---:|---:|---:|---:|---:|---:|
| SmolVLM semantic-only | 47.2 | 77.6 | 86.2 | 60.8 | 66.5 | 83.4 |
| SmolVLM table-only | 5.5 | 12.3 | 16.0 | 9.0 | 10.2 | 37.7 |
| SmolVLM fixed 50/50 | 18.1 | 42.9 | 52.8 | 29.9 | 34.4 | 71.8 |
| SmolVLM global gate | 16.9 | 41.1 | 48.8 | 27.7 | 31.7 | 69.0 |
| SmolVLM query gate | 12.0 | 26.7 | 32.2 | 18.8 | 21.1 | 60.4 |
| SmolVLM reliability gate | 10.4 | 27.6 | 34.7 | 18.5 | 21.6 | 59.5 |
| Gemma semantic-only | 40.2 | 76.4 | 83.7 | 56.0 | 62.4 | 82.2 |
| Gemma table-only | 5.5 | 12.3 | 16.0 | 9.0 | 10.2 | 37.7 |
| Gemma fixed 50/50 | 19.0 | 44.2 | 54.9 | 30.8 | 35.6 | 73.6 |
| Gemma global gate | 18.4 | 44.2 | 53.4 | 30.3 | 34.9 | 73.9 |
| Gemma query gate | 19.9 | 46.6 | 56.1 | 32.0 | 36.9 | 74.5 |
| Gemma reliability gate | 20.6 | 46.3 | 58.3 | 32.6 | 37.8 | 72.1 |

The Gemma training descriptions came from `google/gemma-3-12b-it`, revision `96b6f1eccf38110c56df3a15bffe176da04bfd80`. On CRBench, all these gates consume the available **Qwen** chart descriptions and DePlot tables. Thus their scores measure transfer across description sources, not a full CRBench corpus described by SmolVLM or Gemma. The table view is weak on this benchmark: even the best trained Gemma gate reaches only 37.8 nDCG@10, compared with 69.3 for the frozen Qwen-description baseline.

## Interpretation and scope

Description reranking is the strongest method measured under this restriction. The fixed SigLIP2/description combination is the best reranker-free method. Table evidence reduces full-corpus CRBench retrieval accuracy, including when mixed with a strong image or description view. The repository's trained description/table gates do not overcome this transfer problem.

The previous LongCLIP fine-tuning, synthetic-query augmentation, Statista/Pew pseudo-query training, and branch-specific learned DePlot reranking are outside this protocol. Their earlier scores should not be presented as results of this official-question-only run.

### Consequences for the earlier PDF

The frozen description, LongCLIP, SigLIP2 and fixed-fusion rows can be retained under this query restriction because they were evaluated here on the original CRBench questions. Replace the PDF's gate-transfer rows with the newly trained gate results above and explain the Qwen-description test input. Do not carry over the first- or second-round fine-tuned LongCLIP rows as results of this restricted run: those checkpoints were not retrained under the official-question-only rule. The reranker, BM25 and description/table reciprocal-rank-fusion rows differ slightly from the earlier PDF; use the values from this reevaluation if it is updated.
