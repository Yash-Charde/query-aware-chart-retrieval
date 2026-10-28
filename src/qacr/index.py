"""Offline indexing and online search (the two halves of the deployed system).

    python -m qacr.index build --checkpoint runs/query_gate/best.pt          # once
    python -m qacr.index search --checkpoint runs/query_gate/best.pt \
        --query "Honda overtakes Toyota after 2021" -k 5                      # per question

Every chart is stored once as [z_sem ; z_table]. A query becomes
[alpha*a1*z_q ; (1-alpha)*a2*z_q], so a single inner-product search gives the
exact query-aware ranking with no reranking step. (The reliability gate depends
on the chart, so it is evaluated by brute force instead.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import base_parser, load_config
from .data.store import ChartStore
from .io import resolve_device


def build_faiss(vectors: np.ndarray):
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search; fine for ~20k charts
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    return index


def index_dir(cfg, checkpoint: str, source: str) -> Path:
    return Path(cfg.paths.runs) / Path(checkpoint).parent.name / f"index_{source}"


def main():
    parser = base_parser("Build or query the chart index")
    parser.add_argument("action", choices=["build", "search"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--query", default=None)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    source = args.source or cfg.sources.eval
    device = resolve_device(cfg.train.device)

    from .train import load_model
    import faiss

    model, _ = load_model(args.checkpoint, device)
    out = index_dir(cfg, args.checkpoint, source)
    if args.action == "build":
        store = ChartStore(cfg, [source])
        with torch.no_grad():
            vecs = model.chart_index_vectors(torch.as_tensor(store.H_sem, device=device),
                                             torch.as_tensor(store.H_tab, device=device)).cpu().numpy()
        out.mkdir(parents=True, exist_ok=True)
        faiss.write_index(build_faiss(vecs), str(out / "charts.faiss"))
        (out / "ids.json").write_text(json.dumps({"ids": store.ids, "image_paths": store.image_paths}))
        print(f"indexed {len(store.ids)} charts ({vecs.shape[1]}-d) -> {out}")
        return

    if not args.query:
        raise SystemExit("--query is required for search")
    from .encode.bge import BGEEncoder

    index = faiss.read_index(str(out / "charts.faiss"))
    meta = json.loads((out / "ids.json").read_text())
    encoder = BGEEncoder(cfg.bge.model, device, cfg.bge.max_length)
    h_q = encoder.encode([(cfg.bge.query_instruction or "") + args.query], show_progress=False)
    with torch.no_grad():
        hq = torch.as_tensor(h_q, device=device)
        qv = model.query_index_vectors(hq).cpu().numpy()
        alpha = float(model.alpha(hq)[0, 0])
    scores, rows = index.search(qv.astype(np.float32), args.k)
    print(f"alpha (semantic weight) = {alpha:.2f}, table weight = {1 - alpha:.2f}")
    for rank, (s, r) in enumerate(zip(scores[0], rows[0]), start=1):
        print(f"{rank}. {meta['ids'][r]}  score={s:.3f}  {meta['image_paths'][r]}")


if __name__ == "__main__":
    main()
