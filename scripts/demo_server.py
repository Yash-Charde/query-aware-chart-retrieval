"""Local chart retrieval dashboard backed by the group's BGE and gate models.

Run from anywhere with the Python environment described in docs/LOCAL_MAC.md:

    python scripts/demo_server.py --port 8765

Open http://127.0.0.1:8765. The server binds to localhost by default.
"""
from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / ".pythondeps").is_dir():
    sys.path.insert(0, str(ROOT / ".pythondeps"))

import numpy as np
import torch

from qacr.config import load_config
from qacr.data.store import ChartStore
from qacr.encode.bge import BGEEncoder
from qacr.io import load_charts, load_queries, load_text_cache
from qacr.train import load_model

log = logging.getLogger(__name__)

BASELINES = (
    ("zs_desc", "Qwen description · zero-shot", "Qwen descriptions"),
    ("zs_table", "DePlot table · zero-shot", "DePlot tables"),
    ("zs_equal", "Equal views · zero-shot", "Qwen + DePlot"),
    ("zs_meta", "Qwen metadata · zero-shot", "Qwen metadata"),
)
GATE_LABELS = {
    "sem_only": "Semantic only",
    "table_only": "Table only",
    "fixed": "Fixed weight",
    "global": "Global weight",
    "query_gate": "Query gate",
    "reliability_gate": "Reliability gate",
}
VISUAL_BRANCHES = {
    "nandika_clip_b16": {
        "label": "Nandika · CLIP-B/16 image",
        "group": "Nandika visual model",
        "view": "CLIP-B/16 text query → chart image",
        "model_dir": "clip-vit-base-patch16",
        "dimension": 512,
    },
    "parneet_siglip2_large": {
        "label": "Parneet · SigLIP2 Large-384 image",
        "group": "Parneet visual model",
        "view": "SigLIP2 Large-384 text query → chart image",
        "model_dir": "siglip2-large-patch16-384",
        "dimension": 1024,
        "cache_dir": "cache/parneet_siglip2_large384/crbench/emb",
        "cache_prefix": "siglip2l",
    },
}
LONGCLIP_CACHES = {
    "lc": "Long-CLIP-L · frozen",
    "lcft": "Long-CLIP-L · fine-tuned, mined negatives",
    "lcftnohn": "Long-CLIP-L · fine-tuned, in-batch negatives",
    "lcs2": "Long-CLIP cache · lcs2",
    "lcs3": "Long-CLIP cache · lcs3",
    "lcd0": "Long-CLIP cache · lcd0",
}
LONGCLIP_FUSION = {"lc", "lcft", "lcftnohn"}
VERIFIED_SIGLIP2_NDCG10 = {
    "parneet_siglip2_large": 67.9,
    "parneet_siglip2_large_qwen": 78.5,
}


def normalized_query(text: str) -> str:
    return " ".join(text.split()).casefold()


class DemoState:
    def __init__(self) -> None:
        os.chdir(ROOT)
        model_dir = ROOT / "models/bge-base-en-v1.5"
        if not (model_dir / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"BGE model missing at {model_dir}; see docs/LOCAL_MAC.md"
            )
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        cfg = load_config()
        cfg.train["device"] = "cpu"
        cfg.bge["model"] = str(model_dir)
        self.cfg = cfg
        log.info("Loading CRBench embeddings and text")
        self.store = ChartStore(cfg, ["crbench"])
        self.descriptions = load_text_cache(cfg, "crbench", "qwen_describe", "text")
        self.tables = load_text_cache(cfg, "crbench", "deplot", "table")
        charts = {row["chart_id"]: row for row in load_charts(cfg, "crbench")}
        corpus_root = (ROOT / "data/raw/CRBench/corpus").resolve()
        self.images = {}
        self.titles = {}
        for chart_id, path in zip(self.store.ids, self.store.image_paths):
            image_path = (ROOT / path).resolve()
            if image_path.is_file() and image_path.is_relative_to(corpus_root):
                self.images[chart_id] = image_path
            self.titles[chart_id] = charts[chart_id].get("title") or ""
        if len(self.images) != len(self.store):
            raise FileNotFoundError(
                f"Only {len(self.images)} of {len(self.store)} CRBench images are available. "
                "Check data/raw/CRBench/corpus."
            )

        log.info("Loading local BGE encoder")
        self.encoder = BGEEncoder(cfg.bge.model, device="cpu", max_length=cfg.bge.max_length)
        self.loaded_models = {}
        self.visual_encoders = {}
        self.visual_vectors = {}
        self.benchmark_query_vectors = {}
        self.benchmark_query_indices = {}
        self.benchmark_query_ids = {
            normalized_query(row["text"]): row["query_id"]
            for row in load_queries(cfg, "crbench")
        }
        self.lock = threading.Lock()

        metrics_file = ROOT / "docs/full_chartqa_crbench_metrics.json"
        metrics = json.loads(metrics_file.read_text())["methods"] if metrics_file.is_file() else {}
        self.modes = []
        for mode_id, label, view in BASELINES:
            if mode_id == "zs_meta" and not np.any(self.store.H_meta):
                continue
            self.modes.append(self._mode(mode_id, label, "Baselines", view, metrics))
        for variant, variant_label in (("smol", "SmolVLM"), ("gemma", "Gemma")):
            full_id = f"{variant}_query_gate_all_chartqa"
            if (ROOT / "runs" / full_id / "best.pt").is_file():
                self.modes.append(self._mode(
                    full_id, f"{variant_label} · all eligible ChartQA embeddings",
                    "Full ChartQA training", "Qwen + DePlot CRBench test inputs", metrics
                ))
            for gate, gate_label in GATE_LABELS.items():
                mode_id = f"{variant}_{gate}"
                if (ROOT / "runs" / mode_id / "best.pt").is_file():
                    self.modes.append(self._mode(
                        mode_id, f"{variant_label} pilot · {gate_label}",
                        "Historical local pilot", "Qwen + DePlot CRBench test inputs", metrics
                    ))
        for mode_id, spec in VISUAL_BRANCHES.items():
            cache_prefix = spec.get("cache_prefix")
            directory = (ROOT / spec["cache_dir"] if cache_prefix
                         else ROOT / "cache/branch_models" / mode_id / "emb")
            vectors_path = directory / (f"{cache_prefix}_image.npy" if cache_prefix else "image.npy")
            ids_path = directory / (f"{cache_prefix}_image.ids.json" if cache_prefix else "image.ids.json")
            model_path = ROOT / "models" / spec["model_dir"]
            if not (vectors_path.is_file() and ids_path.is_file()
                    and (cache_prefix or model_path.is_dir())):
                continue
            ids = json.loads(ids_path.read_text())
            matrix = np.load(vectors_path, mmap_mode="r")
            if (len(ids) != len(self.store) or len(set(ids)) != len(ids)
                    or set(ids) != set(self.store.ids)
                    or matrix.shape != (len(ids), spec["dimension"])):
                log.warning("Skipping incomplete %s image cache at %s", mode_id, directory)
                continue
            query_scope = "free_text"
            if cache_prefix:
                query_path = directory / f"{cache_prefix}_query.npy"
                query_ids_path = directory / f"{cache_prefix}_query.ids.json"
                if not (query_path.is_file() and query_ids_path.is_file()):
                    log.warning("Skipping %s: matching query cache is missing", mode_id)
                    continue
                query_ids = json.loads(query_ids_path.read_text())
                query_matrix = np.load(query_path, mmap_mode="r")
                if (query_matrix.shape != (len(self.benchmark_query_ids), spec["dimension"])
                        or len(query_ids) != len(self.benchmark_query_ids)
                        or len(set(query_ids)) != len(query_ids)
                        or set(query_ids) != set(self.benchmark_query_ids.values())):
                    log.warning("Skipping incomplete %s query cache at %s", mode_id, directory)
                    continue
                self.benchmark_query_vectors[mode_id] = np.asarray(query_matrix, dtype=np.float32)
                self.benchmark_query_indices[mode_id] = {
                    query_id: i for i, query_id in enumerate(query_ids)
                }
                query_scope = "crbench_saved"
            row_index = {chart_id: i for i, chart_id in enumerate(ids)}
            self.visual_vectors[mode_id] = np.asarray(
                matrix[[row_index[chart_id] for chart_id in self.store.ids]], dtype=np.float32
            )
            self.modes.append(self._mode(
                mode_id, spec["label"], spec["group"], spec["view"], metrics,
                query_scope=query_scope,
            ))
            if mode_id == "parneet_siglip2_large":
                self.modes.append(self._mode(
                    "parneet_siglip2_large_qwen",
                    "Parneet · SigLIP2 + Qwen fusion",
                    spec["group"], "50/50 per-query z-score fusion", metrics,
                    query_scope=query_scope,
                ))
        cache_dir = ROOT / "cache/crbench/emb"
        for name, label in LONGCLIP_CACHES.items():
            paths = {
                kind: (cache_dir / f"{name}_{kind}.npy",
                       cache_dir / f"{name}_{kind}.ids.json")
                for kind in ("image", "query")
            }
            if not all(path.is_file() for pair in paths.values() for path in pair):
                continue
            image_ids = json.loads(paths["image"][1].read_text())
            query_ids = json.loads(paths["query"][1].read_text())
            image_matrix = np.load(paths["image"][0], mmap_mode="r")
            query_matrix = np.load(paths["query"][0], mmap_mode="r")
            if (image_matrix.shape != (len(self.store), 768)
                    or len(image_ids) != len(self.store)
                    or len(set(image_ids)) != len(image_ids)
                    or set(image_ids) != set(self.store.ids)
                    or query_matrix.shape != (len(self.benchmark_query_ids), 768)
                    or len(query_ids) != len(self.benchmark_query_ids)
                    or len(set(query_ids)) != len(query_ids)
                    or set(query_ids) != set(self.benchmark_query_ids.values())):
                log.warning("Skipping incomplete Long-CLIP cache %s", name)
                continue
            image_index = {chart_id: i for i, chart_id in enumerate(image_ids)}
            self.visual_vectors[name] = np.asarray(
                image_matrix[[image_index[chart_id] for chart_id in self.store.ids]],
                dtype=np.float32,
            )
            self.benchmark_query_vectors[name] = np.asarray(query_matrix, dtype=np.float32)
            self.benchmark_query_indices[name] = {
                query_id: i for i, query_id in enumerate(query_ids)
            }
            self.modes.append(self._mode(
                name, label, "Cached Long-CLIP",
                "Saved CRBench text query → Long-CLIP chart image", metrics,
                query_scope="crbench_saved",
            ))
            if name in LONGCLIP_FUSION:
                self.modes.append(self._mode(
                    f"{name}_qwen", f"{label} + Qwen",
                    "Cached Long-CLIP",
                    "50/50 z-score fusion with Qwen descriptions", metrics,
                    query_scope="crbench_saved",
                ))
        self.mode_ids = {row["id"] for row in self.modes}
        log.info("Ready: %d charts, %d modes", len(self.store), len(self.modes))

    @staticmethod
    def _mode(mode_id: str, label: str, group: str, view: str, metrics: dict,
              query_scope: str = "free_text") -> dict:
        score = metrics.get(mode_id, {}).get("overall", {}).get("ndcg@10")
        ndcg10 = (round(100 * score, 1) if score is not None
                  else VERIFIED_SIGLIP2_NDCG10.get(mode_id))
        return {"id": mode_id, "label": label, "group": group, "view": view,
                "ndcg10": ndcg10,
                "query_scope": query_scope}

    def info(self) -> dict:
        return {
            "chart_count": len(self.store),
            "description_source": "Qwen descriptions on CRBench",
            "table_source": "DePlot tables",
            "modes": self.modes,
            "examples": [
                "percentage of individuals living under two dollars daily from 1820 to 2017",
                "employment rates of White Black Hispanic Asian teens during summer 2021",
                "gold medal counts for leading countries in Summer Olympics 2008",
            ],
        }

    def _trained_model(self, mode_id: str):
        if mode_id not in self.loaded_models:
            checkpoint = ROOT / "runs" / mode_id / "best.pt"
            model, _ = load_model(checkpoint, "cpu")
            with torch.inference_mode():
                h_sem = torch.as_tensor(self.store.H_sem)
                h_tab = torch.as_tensor(self.store.H_tab)
                z_sem, z_tab = model.encode_charts(h_sem, h_tab)
            self.loaded_models[mode_id] = (model, z_sem, z_tab)
        return self.loaded_models[mode_id]

    def _visual_query(self, mode_id: str, query: str) -> np.ndarray:
        if mode_id not in self.visual_encoders:
            spec = VISUAL_BRANCHES[mode_id]
            model_path = str(ROOT / "models" / spec["model_dir"])
            if mode_id == "nandika_clip_b16":
                from qacr.encode.clip import CLIPEncoder
                self.visual_encoders[mode_id] = CLIPEncoder(model_path, device="cpu", resize="direct")
            else:
                from qacr.encode.siglip2 import SigLIP2Encoder
                self.visual_encoders[mode_id] = SigLIP2Encoder(model_path, device="cpu", max_length=64)
        encoder = self.visual_encoders[mode_id]
        if mode_id == "nandika_clip_b16":
            return encoder.encode_texts([query], batch_size=1, show_progress=False)[0]
        inputs = encoder.processor(
            text=[query], padding="max_length", truncation=True,
            max_length=encoder.max_length, return_tensors="pt"
        )
        return encoder._run(encoder.model.get_text_features, inputs)[0].cpu().numpy()

    @staticmethod
    def _zscore(scores: np.ndarray) -> torch.Tensor:
        row = torch.as_tensor(scores).float()
        return (row - row.mean()) / (row.std() + 1e-6)

    def search(self, query: str, mode_id: str, k: int) -> dict:
        query = query.strip()
        if not 2 <= len(query) <= 500:
            raise ValueError("Enter a query between 2 and 500 characters.")
        if mode_id not in self.mode_ids:
            raise ValueError("Choose an available retrieval method.")
        if not 1 <= k <= 10:
            raise ValueError("Show between 1 and 10 charts.")

        started = time.perf_counter()
        with self.lock, torch.inference_mode():
            visual_id = mode_id.removesuffix("_qwen")
            needs_bge = mode_id not in VISUAL_BRANCHES and mode_id not in self.benchmark_query_vectors
            h_q = None
            if needs_bge:
                instruction = self.cfg.bge.query_instruction or ""
                h_q = self.encoder.encode([instruction + query], batch_size=1, show_progress=False)
            alpha = None
            per_chart_alpha = None
            if visual_id in self.visual_vectors:
                if visual_id in self.benchmark_query_vectors:
                    query_id = self.benchmark_query_ids.get(normalized_query(query))
                    if query_id is None:
                        raise ValueError(
                            "This visual model has saved embeddings for the 326 exact "
                            "CRBench queries only. Choose an example query or use a "
                            "free-text retrieval method."
                        )
                    visual_query = self.benchmark_query_vectors[visual_id][
                        self.benchmark_query_indices[visual_id][query_id]
                    ]
                else:
                    visual_query = self._visual_query(visual_id, query)
                scores = visual_query @ self.visual_vectors[visual_id].T
                if mode_id.endswith("_qwen"):
                    description_scores = h_q[0] @ self.store.H_sem.T
                    scores = (0.5 * self._zscore(scores)
                              + 0.5 * self._zscore(description_scores)).numpy()
            elif mode_id == "zs_desc":
                scores = h_q[0] @ self.store.H_sem.T
            elif mode_id == "zs_table":
                scores = h_q[0] @ self.store.H_tab.T
            elif mode_id == "zs_equal":
                scores = 0.5 * (h_q[0] @ self.store.H_sem.T + h_q[0] @ self.store.H_tab.T)
            elif mode_id == "zs_meta":
                scores = h_q[0] @ self.store.H_meta.T
            else:
                model, z_sem, z_tab = self._trained_model(mode_id)
                rel = torch.as_tensor(self.store.R)
                s, _, _, weights = model.score(torch.as_tensor(h_q), z_sem, z_tab, rel)
                scores = s[0].cpu().numpy()
                if weights.shape[1] == 1:
                    alpha = float(weights[0, 0])
                else:
                    per_chart_alpha = weights[0].cpu().numpy()

            best = np.argsort(-scores, kind="stable")[:k]
            results = []
            for rank, index in enumerate(best, start=1):
                i = int(index)
                chart_id = self.store.ids[i]
                row = {
                    "rank": rank,
                    "chart_id": chart_id,
                    "title": self.titles[chart_id],
                    "filename": self.images[chart_id].name,
                    "image_url": "/api/chart?id=" + quote(chart_id, safe=""),
                    "score": round(float(scores[i]), 4),
                    "description": self.descriptions.get(chart_id, ""),
                    "table": self.tables.get(chart_id, ""),
                }
                if per_chart_alpha is not None:
                    row["alpha"] = round(float(per_chart_alpha[i]), 3)
                results.append(row)
        return {"query": query, "mode": mode_id, "alpha": alpha, "results": results,
                "elapsed_ms": round((time.perf_counter() - started) * 1000)}


class DemoHandler(BaseHTTPRequestHandler):
    state: DemoState

    def _send(self, status: HTTPStatus, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: HTTPStatus, value: dict) -> None:
        self._send(status, json.dumps(value, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 - standard library callback name
        url = urlsplit(self.path)
        args = parse_qs(url.query)
        if url.path == "/":
            self._send(HTTPStatus.OK, (ROOT / "demo/index.html").read_bytes(),
                       "text/html; charset=utf-8")
            return
        if url.path == "/api/info":
            self._json(HTTPStatus.OK, self.state.info())
            return
        if url.path == "/api/chart":
            chart_id = args.get("id", [""])[0]
            path = self.state.images.get(chart_id)
            if path is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Chart image not found."})
                return
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._send(HTTPStatus.OK, path.read_bytes(), content_type, "public, max-age=3600")
            return
        if url.path == "/api/search":
            try:
                query = args.get("q", [""])[0]
                mode = args.get("mode", ["zs_desc"])[0]
                k = int(args.get("k", ["5"])[0])
                self._json(HTTPStatus.OK, self.state.search(query, mode, k))
            except (ValueError, TypeError) as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception:  # keep server alive while surfacing failures in the terminal
                log.exception("Search failed")
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR,
                           {"error": "Search failed; see the server terminal."})
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    state = DemoState()
    DemoHandler.state = state
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Chart retrieval demo: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
