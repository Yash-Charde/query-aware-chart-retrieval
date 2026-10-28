"""Run DePlot once per chart and cache the extracted tables.

    python -m qacr.preprocess.deplot --source chartqa
    python -m qacr.preprocess.deplot --source crbench --shard 0 --num-shards 4   # parallel

Output: cache/<source>/deplot.shard<k>.jsonl rows {"chart_id", "table"}.
Re-running skips charts that are already done, so jobs can be restarted.
"""
from __future__ import annotations

import logging

from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import append_jsonl, cache_dir, done_ids, resolve_device
from .common import add_shard_args, batched, charts_to_process, load_images
from .tables import normalize_deplot

log = logging.getLogger(__name__)
PROMPT = "Generate underlying data table of the figure below:"


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = add_shard_args(base_parser("Extract chart tables with DePlot"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    todo = charts_to_process(cfg, args, done_ids(cfg, args.source, "deplot"))
    if not todo:
        return
    import torch
    from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor

    device = resolve_device(cfg.train.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = Pix2StructProcessor.from_pretrained(cfg.deplot.model)
    model = Pix2StructForConditionalGeneration.from_pretrained(cfg.deplot.model, torch_dtype=dtype).to(device).eval()

    out_path = cache_dir(cfg, args.source) / f"deplot.shard{args.shard}.jsonl"
    for batch in tqdm(list(batched(todo, cfg.deplot.batch_size)), desc="deplot"):
        ok, images, errors = load_images(batch)
        rows = errors
        if ok:
            inputs = processor(images=images, text=[PROMPT] * len(images), return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            inputs["flattened_patches"] = inputs["flattened_patches"].to(dtype)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=cfg.deplot.max_new_tokens)
            texts = processor.batch_decode(out, skip_special_tokens=True)
            rows += [{"chart_id": c["chart_id"], "table": normalize_deplot(t)} for c, t in zip(ok, texts)]
        append_jsonl(out_path, rows)


if __name__ == "__main__":
    main()
