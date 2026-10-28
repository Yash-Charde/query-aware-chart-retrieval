"""Generate a semantic description of every chart with Qwen2.5-VL (frozen, cached).

    python -m qacr.preprocess.qwen_describe --source chartqa
    python -m qacr.preprocess.qwen_describe --source crbench --prompt metadata   # metadata baseline text

Output: cache/<source>/qwen_<prompt>.shard<k>.jsonl rows {"chart_id", "text"}.
Use --set qwen.backend=vllm for the full run (needs `pip install vllm`).
"""
from __future__ import annotations

import base64
import io
import logging

from tqdm import tqdm

from ..config import base_parser, load_config
from ..io import append_jsonl, cache_dir, done_ids
from .common import add_shard_args, batched, charts_to_process, load_images

log = logging.getLogger(__name__)

PROMPTS = {
    # Section 3.2.1 of the proposal.
    "describe": (
        "Describe this chart in 3 to 5 plain sentences for a search engine. State the chart "
        "type and its subject, the x-axis and y-axis variables with units and labels where "
        "visible, the overall trend (increases or decreases), the highest and lowest points, "
        "and any other important change or pattern. Only report values you can read from the "
        "chart; do not guess. Do not use bullet points or markdown."
    ),
    # Text-only transcription for the metadata baseline (no interpretation).
    "metadata": (
        "Transcribe only the text printed on this chart: the title, subtitle, axis labels, "
        "legend entries and any caption or source note. Do not describe the data or trends. "
        "Return one line per item, like 'Title: ...'."
    ),
}


def _generate_hf(cfg, images, prompt, state):
    import torch

    if "model" not in state:
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        state["processor"] = AutoProcessor.from_pretrained(
            cfg.qwen.model, min_pixels=cfg.qwen.min_pixels, max_pixels=cfg.qwen.max_pixels)
        state["processor"].tokenizer.padding_side = "left"
        state["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg.qwen.model, torch_dtype=torch.bfloat16, device_map="auto").eval()
    processor, model = state["processor"], state["model"]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=cfg.qwen.max_new_tokens, do_sample=False)
    out = out[:, inputs["input_ids"].shape[1]:]
    return [t.strip() for t in processor.batch_decode(out, skip_special_tokens=True)]


def _data_url(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _generate_vllm(cfg, images, prompt, state):
    if "llm" not in state:
        from vllm import LLM, SamplingParams

        state["llm"] = LLM(model=cfg.qwen.model, limit_mm_per_prompt={"image": 1}, max_model_len=8192,
                           mm_processor_kwargs={"min_pixels": cfg.qwen.min_pixels, "max_pixels": cfg.qwen.max_pixels})
        state["params"] = SamplingParams(temperature=0.0, max_tokens=cfg.qwen.max_new_tokens)
    convs = [[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": _data_url(img)}},
        {"type": "text", "text": prompt}]}] for img in images]
    outs = state["llm"].chat(convs, state["params"], use_tqdm=False)
    return [o.outputs[0].text.strip() for o in outs]


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = add_shard_args(base_parser("Describe charts with Qwen2.5-VL"))
    parser.add_argument("--prompt", default="describe", choices=sorted(PROMPTS))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    name = f"qwen_{args.prompt}"
    todo = charts_to_process(cfg, args, done_ids(cfg, args.source, name))
    generate = _generate_vllm if cfg.qwen.backend == "vllm" else _generate_hf
    # vLLM schedules its own batching, so give it bigger chunks.
    size = cfg.qwen.batch_size * (32 if cfg.qwen.backend == "vllm" else 1)
    out_path = cache_dir(cfg, args.source) / f"{name}.shard{args.shard}.jsonl"
    state: dict = {}
    for batch in tqdm(list(batched(todo, size)), desc=name):
        ok, images, errors = load_images(batch)
        rows = errors
        if ok:
            texts = generate(cfg, images, PROMPTS[args.prompt], state)
            rows += [{"chart_id": c["chart_id"], "text": t} for c, t in zip(ok, texts)]
        append_jsonl(out_path, rows)


if __name__ == "__main__":
    main()
