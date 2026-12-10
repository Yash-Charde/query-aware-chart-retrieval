"""Generate a semantic description of every chart with Qwen2.5-VL (frozen, cached).

    python -m qacr.preprocess.qwen_describe --source chartqa
    python -m qacr.preprocess.qwen_describe --source crbench --prompt metadata   # metadata baseline text
    python -m qacr.preprocess.qwen_describe --source chartqa --prompt insight    # fine-tuning text
    python -m qacr.preprocess.qwen_describe --source chartqa --prompt pquery     # fine-tuning queries

Output: cache/<source>/qwen_<prompt>.shard<k>.jsonl rows {"chart_id", "text"}.
Backends: hf (transformers, default) or server (any OpenAI-compatible endpoint, e.g. a
vLLM server from Sol's shared container via scripts/sol_qwen_server.sbatch, or the RC
LLM API). The server backend is much faster for the full run.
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
    # ChartFinder-style insights for fine-tuning (visual, statistical, task); one per line.
    "insight": (
        "Write three short insights about this chart, one per line, each 15 to 40 words. "
        "Line 1 (visual): what the chart shows and how it looks. Line 2 (statistics): the key "
        "trend, comparison or extreme value you can read from it. Line 3 (task): what a person "
        "could use this chart for or which question it answers. Only report values you can read "
        "from the chart. No labels, numbering, bullet points or markdown."
    ),
    # Search-style training queries for fine-tuning, in the two styles CRBench evaluates (precise and
    # fuzzy). Written from the chart alone: CRBench queries are never shown to the model.
    "pquery": (
        "You are helping build a search engine for charts. Write two search queries that a person "
        "might type to find this exact chart among many similar-looking charts. Line 1 starts with "
        "'Precise:' and names the specific subject, groups, time range or values shown, so that it "
        "fits this chart and not a similar one. Line 2 starts with 'Fuzzy:' and describes the need "
        "vaguely, as someone who remembers only the general topic and pattern (for example a rising "
        "trend, or which group is largest), without exact numbers or the exact title. Each query 10 "
        "to 30 words. Only use information visible in the chart. No markdown."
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


def _data_url(img, max_pixels: int | None = None) -> str:
    """PNG data URL; large images are shrunk to max_pixels first (saves upload time)."""
    if max_pixels and img.width * img.height > max_pixels:
        scale = (max_pixels / (img.width * img.height)) ** 0.5
        img = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _post_chat(url: str, payload: dict, api_key: str | None, retries: int = 6, timeout: int = 600) -> str:
    """One OpenAI-style chat completion, retrying when the server is busy (429/5xx)."""
    import json
    import time
    import urllib.error
    import urllib.request

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read())
            return (body["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"request failed: {exc}") from exc
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError("unreachable")


def _generate_server(cfg, images, prompt, state):
    """Any OpenAI-compatible endpoint: a vLLM server from Sol's shared container
    (scripts/sol_qwen_server.sbatch) or the RC LLM API (https://openai.rc.asu.edu/v1)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    qc = cfg.qwen
    url = qc.server_url.rstrip("/") + "/chat/completions"
    api_key = os.environ.get(qc.get("api_key_env") or "OPENAI_API_KEY")
    model = qc.get("server_model") or qc.model

    def one(img):
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": _data_url(img, qc.max_pixels)}},
                {"type": "text", "text": prompt}]}],
            "temperature": 0.0,
            "max_tokens": qc.max_new_tokens,
        }
        return _post_chat(url, payload, api_key)

    if "pool" not in state:
        state["pool"] = ThreadPoolExecutor(max_workers=int(qc.get("concurrency", 16)))
    return list(state["pool"].map(one, images))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = add_shard_args(base_parser("Describe charts with Qwen2.5-VL"))
    parser.add_argument("--prompt", default="describe", choices=sorted(PROMPTS))
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)

    name = f"qwen_{args.prompt}"
    todo = charts_to_process(cfg, args, done_ids(cfg, args.source, name))
    if cfg.qwen.backend not in ("hf", "server"):
        raise SystemExit("qwen.backend must be hf or server")
    generate = _generate_server if cfg.qwen.backend == "server" else _generate_hf
    # the server batches requests itself, so send bigger chunks between cache writes
    size = int(cfg.qwen.get("concurrency", 16)) * 4 if cfg.qwen.backend == "server" else cfg.qwen.batch_size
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
