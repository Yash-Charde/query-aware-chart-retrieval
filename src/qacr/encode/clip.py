"""Encode chart images and query texts with a frozen CLIP-style model (image-text baseline).

    python -m qacr.encode.clip --source crbench
    python -m qacr.encode.clip --source crbench --set clip.model=openai/clip-vit-large-patch14-336 clip.name=clip336
    python -m qacr.encode.clip --source crbench --set clip.model=google/siglip-so400m-patch14-384 clip.name=siglip

Output: cache/<source>/emb/<name>_image.npy and <name>_query.npy (float16, L2-normalized),
where <name> is clip.name ("clip" by default). Evaluate with
`python -m qacr.evaluate.run --methods zs_clip zs_clip_desc rrf_clip_desc`
(replace "clip" by the name you chose).

This is a comparison baseline, not part of our method: it matches the query directly against
the chart image, the way ChartFinder (a CLIP-based retriever) does, instead of against the
Qwen description and DePlot table. CLIP's text side reads at most 77 tokens; longer queries
are truncated, and the number of truncated queries is logged.
"""
from __future__ import annotations

import logging

import numpy as np
from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import load_charts, load_queries, resolve_device, save_embeddings
from ..preprocess.common import batched, load_images

log = logging.getLogger(__name__)
FIELDS = ["query", "image"]


class CLIPEncoder:
    """Frozen dual encoder (CLIP or SigLIP from Hugging Face); returns L2-normalized vectors."""

    def __init__(self, model_name: str, device: str = "auto"):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = resolve_device(device)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(self.device).eval()
        tok = self.processor.tokenizer
        # SigLIP was trained with max-length padding; CLIP with ordinary padding.
        self.pad = "max_length" if "siglip" in model_name.lower() else True
        limit = getattr(self.model.config, "text_config", None)
        self.max_length = int(getattr(limit, "max_position_embeddings", 0) or tok.model_max_length or 77)

    def _norm(self, x):
        # transformers 4.x returns the projected features as a tensor; 5.x wraps them in an
        # output object whose pooler_output holds the same projected features.
        if not isinstance(x, self.torch.Tensor):
            x = x.pooler_output
        return self.torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    def count_truncated(self, texts: list[str]) -> int:
        tok = self.processor.tokenizer
        return sum(len(ids) > self.max_length for ids in tok(texts, truncation=False)["input_ids"])

    def encode_texts(self, texts: list[str], batch_size: int = 256, show_progress: bool = True) -> np.ndarray:
        out = []
        for chunk in tqdm(list(batched(texts, batch_size)), desc="clip text", disable=not show_progress):
            batch = self.processor.tokenizer(chunk, padding=self.pad, truncation=True,
                                             max_length=self.max_length, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out.append(self._norm(self.model.get_text_features(**batch)))
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def encode_images(self, images: list, show_progress: bool = False) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.device, self.dtype)
        with self.torch.inference_mode():
            return self._norm(self.model.get_image_features(pixel_values=pixels))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = base_parser("Encode chart images and queries with frozen CLIP")
    parser.add_argument("--source", required=True)
    parser.add_argument("--fields", nargs="+", default=FIELDS, choices=FIELDS)
    parser.add_argument("--limit", type=int, default=None, help="only encode N charts/queries (for testing)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    cc = cfg.clip
    encoder = CLIPEncoder(cc.model, cfg.train.device)
    log.info("%s: text side reads at most %d tokens", cc.model, encoder.max_length)

    if "query" in args.fields:
        qs = load_queries(cfg, args.source)[: args.limit]
        texts = [q["text"] for q in qs]
        n_long = encoder.count_truncated(texts)
        if n_long:
            log.warning("%d of %d queries are longer than %d tokens and are truncated",
                        n_long, len(texts), encoder.max_length)
        emb = encoder.encode_texts(texts, cc.text_batch_size)
        save_embeddings(cfg, args.source, f"{cc.name}_query", [q["query_id"] for q in qs], emb)
        print(f"{args.source}/{cc.name}_query: {len(qs)} vectors")

    if "image" in args.fields:
        charts = load_charts(cfg, args.source)[: args.limit]
        ids, vecs, failed = [], [], 0
        for chunk in tqdm(list(batched(charts, cc.image_batch_size)), desc="clip image"):
            ok, images, errors = load_images(chunk)
            failed += len(errors)
            if ok:
                vecs.append(encoder.encode_images(images))
                ids += [c["chart_id"] for c in ok]
        if failed:
            log.warning("%d of %d images could not be opened and are left out", failed, len(charts))
        if ids:
            save_embeddings(cfg, args.source, f"{cc.name}_image", ids, np.concatenate(vecs))
        print(f"{args.source}/{cc.name}_image: {len(ids)} vectors")


if __name__ == "__main__":
    main()
