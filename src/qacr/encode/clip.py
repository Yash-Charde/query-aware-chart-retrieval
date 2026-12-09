"""Encode chart images and query texts with a frozen CLIP-style model (image-text baseline).

    python -m qacr.encode.clip --source crbench
    python -m qacr.encode.clip --source crbench --set clip.model=openai/clip-vit-large-patch14-336 clip.name=clip336
    python -m qacr.encode.clip --source crbench --set clip.model=google/siglip-so400m-patch14-384 clip.name=siglip

Output: cache/<source>/emb/<name>_image.npy and <name>_query.npy (float16, L2-normalized),
where <name> is clip.name ("clip" by default). Evaluate with
`python -m qacr.evaluate.run --methods zs_clip zs_clip_desc rrf_clip_desc`
(replace "clip" by the name you chose).

It matches the query directly against the chart image, the way ChartFinder (a fine-tuned
Long-CLIP) does, instead of against the Qwen description and DePlot table. clip.model can be any
CLIP/SigLIP checkpoint, including Long-CLIP (zer0int/LongCLIP-L-Diffusers, 248 text tokens) and a
model fine-tuned with `python -m qacr.finetune_clip` (runs/<run_name>/best). The text side reads at
most the model's token limit (77 for CLIP); longer queries are truncated and counted in the log.

Images: clip.resize=direct (default) resizes the whole chart to the model's input size, as
ChartFinder does, so titles and axis labels are never cropped; clip.resize=crop uses the model's
own resize + center crop.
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


class ImageTransform:
    """PIL image -> normalized float array (3, H, W), matching the model's processor.

    direct: resize the whole image to H x W (no crop). crop: the processor's own pipeline.
    """

    def __init__(self, processor, resize: str = "direct"):
        ip = getattr(processor, "image_processor", processor)
        self.ip, self.resize = ip, resize
        size = getattr(ip, "crop_size", None) if getattr(ip, "do_center_crop", False) else None
        size = size or getattr(ip, "size", None) or {"height": 224, "width": 224}
        if "height" in size:
            self.hw = (int(size["height"]), int(size["width"]))
        else:
            edge = int(size.get("shortest_edge", 224))
            self.hw = (edge, edge)
        self.mean = np.asarray(getattr(ip, "image_mean", [0.5, 0.5, 0.5]), np.float32)[:, None, None]
        self.std = np.asarray(getattr(ip, "image_std", [0.5, 0.5, 0.5]), np.float32)[:, None, None]
        if resize not in ("direct", "crop"):
            raise ValueError(f"clip.resize must be direct or crop, not {resize}")

    def __call__(self, image) -> np.ndarray:
        from PIL import Image

        image = image.convert("RGB")
        if self.resize == "crop":
            return self.ip(images=image, return_tensors="np")["pixel_values"][0].astype(np.float32)
        h, w = self.hw
        arr = np.asarray(image.resize((w, h), Image.BICUBIC), np.float32).transpose(2, 0, 1) / 255.0
        return (arr - self.mean) / self.std

    def batch(self, images) -> np.ndarray:
        return np.stack([self(im) for im in images])


def load_dual_encoder(model_name: str, dtype=None):
    """(model, processor, text token limit) for any CLIP/SigLIP-style checkpoint, Long-CLIP included."""
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    kwargs = {"torch_dtype": dtype} if dtype is not None else {}
    model = AutoModel.from_pretrained(model_name, **kwargs)
    tc = getattr(model.config, "text_config", None)
    limit = int(getattr(tc, "max_position_embeddings", 0) or processor.tokenizer.model_max_length or 77)
    return model, processor, limit


def features(torch, out):
    """transformers 4.x returns projected features as a tensor; 5.x wraps them (pooler_output)."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class CLIPEncoder:
    """Frozen dual encoder (CLIP, Long-CLIP or SigLIP from Hugging Face); returns L2-normalized vectors."""

    def __init__(self, model_name: str, device: str = "auto", resize: str = "direct"):
        import torch

        self.torch = torch
        self.device = resolve_device(device)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dtype = dtype
        model, self.processor, self.max_length = load_dual_encoder(model_name, dtype)
        self.model = model.to(self.device).eval()
        self.transform = ImageTransform(self.processor, resize)
        # SigLIP was trained with max-length padding; CLIP with ordinary padding.
        self.pad = "max_length" if "siglip" in model_name.lower() else True

    def _norm(self, x):
        # transformers 4.x returns the projected features as a tensor; 5.x wraps them in an
        # output object whose pooler_output holds the same projected features.
        x = features(self.torch, x)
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
        pixels = self.torch.as_tensor(self.transform.batch(images)).to(self.device, self.dtype)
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
    encoder = CLIPEncoder(cc.model, cfg.train.device, cc.get("resize", "direct"))
    log.info("%s: text side reads at most %d tokens; images: %s resize %s", cc.model, encoder.max_length,
             encoder.transform.resize, encoder.transform.hw)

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
