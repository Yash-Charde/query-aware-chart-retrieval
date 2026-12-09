"""Encode chart images and queries with a frozen SigLIP2 model.

Embedding filenames are prefixed by ``cfg.siglip2.name``:

- ``<name>_query.npy`` and ``<name>_query.ids.json``
- ``<name>_image.npy`` and ``<name>_image.ids.json``

Optional text fields use the same ``<name>_<field>`` naming convention, so
SigLIP2 outputs do not overwrite the existing BGE query or description vectors.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import (
    load_charts,
    load_queries,
    read_lines,
    resolve_device,
    save_embeddings,
)
from .bge import texts_for_field

log = logging.getLogger(__name__)
ImageFile.LOAD_TRUNCATED_IMAGES = True

FIELDS = ["query", "siglip2_image", "table", "gold_table", "meta"]


class SigLIP2Encoder:
    """L2-normalized SigLIP2 image and text embeddings."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_length: int = 64,
    ):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = resolve_device(device)
        self.max_length = max_length
        self.processor = AutoProcessor.from_pretrained(model_name)

        if self.device == "cuda":
            self.dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
        else:
            self.dtype = torch.float32

        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
        ).to(self.device).eval()

        self.output_dim = getattr(
            self.model.config,
            "projection_dim",
            768,
        )

    def _to_device(self, inputs):
        return {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

    def _normalize(self, features):
        if not self.torch.is_tensor(features):
            if hasattr(features, "pooler_output"):
                features = features.pooler_output
            elif isinstance(features, (tuple, list)):
                features = features[0]
            else:
                raise TypeError(
                    f"Unexpected feature output: {type(features)!r}"
                )

        return self.torch.nn.functional.normalize(
            features.float(),
            dim=-1,
        )

    def _run(self, feature_function, inputs):
        inputs = self._to_device(inputs)

        with self.torch.inference_mode():
            if self.device == "cuda":
                with self.torch.autocast(
                    device_type="cuda",
                    dtype=self.dtype,
                ):
                    features = feature_function(**inputs)
            else:
                features = feature_function(**inputs)

        return self._normalize(features)

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int,
        description: str,
    ) -> np.ndarray:
        output = []

        for start in tqdm(
            range(0, len(texts), batch_size),
            desc=description,
        ):
            batch = texts[start : start + batch_size]

            inputs = self.processor(
                text=batch,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            features = self._run(
                self.model.get_text_features,
                inputs,
            )
            output.append(features.cpu().numpy())

        if not output:
            return np.zeros(
                (0, self.output_dim),
                dtype=np.float32,
            )

        return np.concatenate(output)

    def encode_images(
        self,
        charts: list[dict],
        batch_size: int,
    ) -> tuple[list[str], np.ndarray]:
        saved_ids: list[str] = []
        output = []

        for start in tqdm(
            range(0, len(charts), batch_size),
            desc="siglip2-images",
        ):
            images = []
            batch_ids = []

            for chart in charts[start : start + batch_size]:
                image_path = Path(chart["image_path"])

                try:
                    with Image.open(image_path) as image:
                        images.append(image.convert("RGB"))

                    batch_ids.append(chart["chart_id"])

                except Exception as exc:
                    log.warning(
                        "Skipping unreadable image %s: %s",
                        image_path,
                        exc,
                    )

            if not images:
                continue

            inputs = self.processor(
                images=images,
                return_tensors="pt",
            )

            features = self._run(
                self.model.get_image_features,
                inputs,
            )

            output.append(features.cpu().numpy())
            saved_ids.extend(batch_ids)

        if not output:
            return saved_ids, np.zeros(
                (0, self.output_dim),
                dtype=np.float32,
            )

        return saved_ids, np.concatenate(output)


def query_texts(
    cfg,
    source: str,
) -> tuple[list[str], list[str]]:
    """Return raw queries without BGE's retrieval instruction."""

    queries = load_queries(cfg, source)

    return (
        [query["query_id"] for query in queries],
        [query["text"] for query in queries],
    )


def charts_for_images(
    cfg,
    source: str,
    skip_excluded: bool,
) -> list[dict]:
    charts = load_charts(cfg, source)

    if skip_excluded:
        excluded = read_lines(
            Path(cfg.paths.processed) / "excluded_charts.txt"
        )

        charts = [
            chart
            for chart in charts
            if chart["chart_id"] not in excluded
        ]

    return charts


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    parser = base_parser(
        "Encode charts and text with frozen SigLIP2"
    )

    parser.add_argument("--source", required=True)

    parser.add_argument(
        "--fields",
        nargs="+",
        default=["query", "siglip2_image", "table", "meta"],
        choices=FIELDS,
    )

    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-excluded", action="store_true")

    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    output_name = cfg.siglip2.get("name", "siglip2")

    encoder = SigLIP2Encoder(
        cfg.siglip2.model,
        cfg.train.device,
        cfg.siglip2.max_length,
    )

    for field in args.fields:
        if field == "siglip2_image":
            charts = charts_for_images(
                cfg,
                args.source,
                args.skip_excluded,
            )

            if args.limit is not None:
                charts = charts[: args.limit]

            ids, embeddings = encoder.encode_images(
                charts,
                cfg.siglip2.batch_size,
            )

        else:
            if field == "query":
                ids, texts = query_texts(cfg, args.source)
            else:
                ids, texts = texts_for_field(
                    cfg,
                    args.source,
                    field,
                )

            if args.limit is not None:
                ids = ids[: args.limit]
                texts = texts[: args.limit]

            if not ids:
                log.warning(
                    "%s/%s: nothing to encode",
                    args.source,
                    field,
                )
                continue

            embeddings = encoder.encode_texts(
                texts,
                cfg.siglip2.batch_size,
                f"siglip2-{field}",
            )

        if not ids:
            log.warning(
                "%s/%s: no valid items",
                args.source,
                field,
            )
            continue

        output_field = (
            f"{output_name}_image"
            if field == "siglip2_image"
            else f"{output_name}_{field}"
        )

        save_embeddings(
            cfg,
            args.source,
            output_field,
            ids,
            embeddings,
        )

        log.info(
            "%s/%s: saved %s",
            args.source,
            output_field,
            embeddings.shape,
        )


if __name__ == "__main__":
    main()
