# Local chart retrieval dashboard

The dashboard accepts a natural-language query, encodes it with BGE, ranks
the full CRBench corpus using the group's saved embeddings and retrieval
models, and shows the top chart images alongside their Qwen descriptions and
DePlot tables.

## Start it on this Mac

From `chart-retr-git`:

```bash
bash scripts/run_demo.sh
```

Open **http://127.0.0.1:8765** in a browser. Keep the terminal open during
the presentation; stop the server with `Ctrl+C`. To choose another port:

```bash
bash scripts/run_demo.sh --port 8766
```

The script uses the local Python 3.11 environment. On another machine, set
`DEMO_PYTHON=/path/to/python` after installing the project dependencies.
The demo also needs the local BGE model at `models/bge-base-en-v1.5`, the
CRBench processed JSONL and BGE cache, the corpus images, and any trained
checkpoints you want to show. These large files are excluded from Git.
See [LOCAL_MAC.md](LOCAL_MAC.md) for their local paths and provenance.

## What to show

1. Enter a query or click an example. The top-ranked chart appears large,
   with the next matches below it.
2. Open the extracted DePlot table on a result card.
3. Switch retrieval methods to compare the Qwen description baseline with
   the full-cache SmolVLM or Gemma query gate. The result panel shows the
   gate's semantic weight when available. Earlier checkpoints are separately
   labeled as historical local pilots.
4. Select a Long-CLIP mode and click an example query to compare the frozen,
   fine-tuned, and fixed Qwen-fusion rankings using the newly copied CRBench
   embedding caches.
5. Select Parneet's SigLIP2 Large-384 image mode or its 50/50 Qwen fusion to
   compare her saved CRBench embeddings on the same example queries.

The full CRBench corpus has **21,862 charts**. Its test descriptions are
**Qwen-generated**. The full-cache SmolVLM and Gemma checkpoints were trained
on all eligible, overlap-filtered ChartQA embeddings and evaluated on CRBench.
The demo does not imply that full CRBench SmolVLM or Gemma descriptions are
available. Historical pilot checkpoints used separate validation selection.

The Long-CLIP modes read matched `lc*_{image,query}.npy` and
`lc*_{image,query}.ids.json` files from `cache/crbench/emb`. The server checks
chart and query IDs before offering each mode, so scores cannot be attached to
the wrong charts. These modes accept the **326 saved CRBench query texts**
(case and extra spaces are ignored). The example chips are exact benchmark
queries. A new free-form query requires the matching Long-CLIP text encoder or
fine-tuned checkpoint, which has not been copied to this Mac; use a BGE-based
mode for free-form queries. The `lcs2`, `lcs3`, and `lcd0` cache labels retain
their raw run names because their model settings are not documented locally.

The SigLIP2 modes read `siglip2l_image.npy`, `siglip2l_query.npy`, and their
`.ids.json` files from `cache/parneet_siglip2_large384/crbench/emb`. They also
require exact saved CRBench query text. The dashboard checks both ID lists
against its CRBench corpus and uses the BGE/Qwen description score for the
fixed 50/50 fusion. The other ChartQA and Chart-to-Text SigLIP2 caches copied
from Parneet are kept locally but are not used by this CRBench dashboard.
The copied CRBench cache was checked against the local benchmark: image-only
R@1/R@5/R@10/nDCG@10 = 50.0/77.0/87.4/67.9, and fixed fusion =
60.1/90.5/96.0/78.5 (percent), matching Parneet's branch report.

The server binds to `127.0.0.1` by default and uses the group's scoring
functions. It scans the 21,862 cached vectors directly, which is responsive
at this corpus size and avoids requiring FAISS on this Mac. New queries in
BGE-based modes need only BGE encoding; chart image and text preprocessing is
already cached.
