"""Encode chart images and queries with frozen CLIP ViT-B/16.

Outputs:
    cache/<source>/emb/clip_image.npy
    cache/<source>/emb/clip_image.ids.json
    cache/<source>/emb/clip_query.npy
    cache/<source>/emb/clip_query.ids.json
"""

from __future__ import annotations

import logging

import numpy as np
from PIL import Image
from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import (
    load_charts,
    load_queries,
    resolve_device,
    save_embeddings,
)

log = logging.getLogger(__name__)


class CLIPEncoder:
    """Frozen CLIP ViT-B/16 image/text encoder."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
    ):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = resolve_device(device)

        log.info(
            "Loading CLIP model %s on %s",
            model_name,
            self.device,
        )

        self.processor = CLIPProcessor.from_pretrained(
            model_name
        )

        dtype = (
            torch.float16
            if self.device == "cuda"
            else torch.float32
        )

        self.model = CLIPModel.from_pretrained(
            model_name,
            torch_dtype=dtype,
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        log.info(
            "CLIP projection dimension: %s",
            self.model.config.projection_dim,
        )

    # ---------------------------------------------------------
    # IMAGE ENCODING
    # ---------------------------------------------------------

    def encode_images(
        self,
        paths: list[str],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Encode chart images into normalized CLIP vectors."""

        outputs = []

        for start in tqdm(
            range(0, len(paths), batch_size),
            desc="CLIP images",
        ):
            batch_paths = paths[
                start:start + batch_size
            ]

            images = []

            for path in batch_paths:
                with Image.open(path) as image:
                    images.append(
                        image.convert("RGB")
                    )

            inputs = self.processor(
                images=images,
                return_tensors="pt",
            )

            pixel_values = inputs[
                "pixel_values"
            ].to(self.device)

            with self.torch.inference_mode():

                # Run the CLIP vision encoder.
                vision_outputs = self.model.vision_model(
                    pixel_values=pixel_values
                )

                # pooler_output is the pooled vision
                # representation before CLIP projection.
                pooled = vision_outputs.pooler_output

                # Project into CLIP's shared image/text space.
                features = self.model.visual_projection(
                    pooled
                )

                # Convert to float32 before normalization.
                features = features.float()

                # L2 normalization makes dot product equal
                # cosine similarity.
                features = (
                    self.torch.nn.functional.normalize(
                        features,
                        p=2,
                        dim=-1,
                    )
                )

            outputs.append(
                features.cpu().numpy()
            )

        if not outputs:
            return np.zeros(
                (
                    0,
                    self.model.config.projection_dim,
                ),
                dtype=np.float32,
            )

        embeddings = np.concatenate(
            outputs,
            axis=0,
        )

        return embeddings.astype(
            np.float32,
            copy=False,
        )

    # ---------------------------------------------------------
    # TEXT ENCODING
    # ---------------------------------------------------------

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 128,
    ) -> np.ndarray:
        """Encode query text into normalized CLIP vectors."""

        outputs = []

        for start in tqdm(
            range(0, len(texts), batch_size),
            desc="CLIP queries",
        ):
            batch_texts = texts[
                start:start + batch_size
            ]

            inputs = self.processor(
                text=batch_texts,
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )

            input_ids = inputs[
                "input_ids"
            ].to(self.device)

            attention_mask = inputs[
                "attention_mask"
            ].to(self.device)

            with self.torch.inference_mode():

                # Run CLIP's text encoder.
                text_outputs = self.model.text_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

                # Pooled text representation before
                # CLIP projection.
                pooled = text_outputs.pooler_output

                # Project into the SAME shared space
                # as the image representation.
                features = self.model.text_projection(
                    pooled
                )

                features = features.float()

                features = (
                    self.torch.nn.functional.normalize(
                        features,
                        p=2,
                        dim=-1,
                    )
                )

            outputs.append(
                features.cpu().numpy()
            )

        if not outputs:
            return np.zeros(
                (
                    0,
                    self.model.config.projection_dim,
                ),
                dtype=np.float32,
            )

        embeddings = np.concatenate(
            outputs,
            axis=0,
        )

        return embeddings.astype(
            np.float32,
            copy=False,
        )


def main():
    """CLI entry point."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(message)s",
    )

    parser = base_parser(
        "Encode charts and queries "
        "with CLIP ViT-B/16"
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Dataset source, e.g. chartqa",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "images",
            "queries",
            "all",
        ],
        default="all",
        help="What to encode",
    )

    args = parser.parse_args()

    cfg = load_config(
        args.config,
        args.set,
    )

    # ---------------------------------------------------------
    # Load CLIP
    # ---------------------------------------------------------

    encoder = CLIPEncoder(
        cfg.clip.model,
        cfg.train.device,
    )

    print(
        "CLIP model:",
        cfg.clip.model,
    )

    print(
        "Device:",
        encoder.device,
    )

    print(
        "Projection dimension:",
        encoder.model.config.projection_dim,
    )

    # ---------------------------------------------------------
    # IMAGE EMBEDDINGS
    # ---------------------------------------------------------

    if args.mode in (
        "images",
        "all",
    ):

        charts = load_charts(
            cfg,
            args.source,
        )

        chart_ids = [
            chart["chart_id"]
            for chart in charts
        ]

        image_paths = [
            chart["image_path"]
            for chart in charts
        ]

        print(
            f"Encoding {len(chart_ids)} "
            f"chart images..."
        )

        image_embeddings = (
            encoder.encode_images(
                image_paths,
                cfg.clip.batch_size,
            )
        )

        print(
            "Image embedding shape:",
            image_embeddings.shape,
        )

        save_embeddings(
            cfg,
            args.source,
            "clip_image",
            chart_ids,
            image_embeddings,
        )

        print(
            f"Saved {args.source}/"
            f"clip_image embeddings."
        )

    # ---------------------------------------------------------
    # QUERY EMBEDDINGS
    # ---------------------------------------------------------

    if args.mode in (
        "queries",
        "all",
    ):

        queries = load_queries(
            cfg,
            args.source,
        )

        query_ids = [
            query["query_id"]
            for query in queries
        ]

        query_texts = [
            query["text"]
            for query in queries
        ]

        print(
            f"Encoding {len(query_ids)} "
            f"queries..."
        )

        query_embeddings = (
            encoder.encode_texts(
                query_texts,
                cfg.clip.batch_size,
            )
        )

        print(
            "Query embedding shape:",
            query_embeddings.shape,
        )

        save_embeddings(
            cfg,
            args.source,
            "clip_query",
            query_ids,
            query_embeddings,
        )

        print(
            f"Saved {args.source}/"
            f"clip_query embeddings."
        )


if __name__ == "__main__":
    main()
