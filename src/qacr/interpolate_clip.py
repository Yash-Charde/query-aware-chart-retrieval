"""Weight-space mixes of fine-tuned CLIP-style models: WiSE-FT interpolation and model soups.

No training. Each mix is scored on the validation charts with the same metrics as fine-tuning
(qacr.finetune_clip), so the mixing weight is chosen on validation, never on CRBench.

    # WiSE-FT: (1 - a) * starting model + a * fine-tuned model, for several a
    python -m qacr.interpolate_clip --finetuned runs/longclip_ft/best --alphas 0.3 0.5 0.7 --out longclip_wise
    # model soup: plain average of several fine-tuned models (same starting model)
    python -m qacr.interpolate_clip --soup runs/longclip_ft/best runs/longclip_ft_nohn/best --out longclip_soup

Output: runs/<out>_a<alpha>/ (or runs/<out>/ for a soup) in Hugging Face format, usable as
clip.model, and runs/<out>_val.json with the validation metrics of every mix; the line marked
"best" (by finetune.select_metric) is the one to encode and evaluate on CRBench.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from .config import base_parser, load_config
from .data.store import excluded_ids
from .encode.clip import ImageTransform, load_dual_encoder
from .finetune_clip import load_val, setup_validation, validate
from .io import resolve_device

log = logging.getLogger(__name__)


def mix_state(states: list[dict], weights: list[float]) -> dict:
    """Weighted sum of state dicts (floating tensors only; others are taken from the first)."""
    out = {}
    for k, v in states[0].items():
        if torch.is_floating_point(v):
            out[k] = sum(w * s[k].float() for s, w in zip(states, weights)).to(v.dtype)
        else:
            out[k] = v
    return out


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = base_parser("WiSE-FT interpolation / model soups of fine-tuned CLIP-style models")
    parser.add_argument("--finetuned", help="fine-tuned model folder (runs/<run>/best)")
    parser.add_argument("--start", default=None, help="starting model (default: finetune.model)")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5])
    parser.add_argument("--soup", nargs="+", default=None, help="fine-tuned folders to average instead")
    parser.add_argument("--out", required=True, help="output name under paths.runs")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ft = cfg.finetune
    runs = Path(cfg.paths.runs)
    if bool(args.soup) == bool(args.finetuned):
        raise SystemExit("give either --finetuned (WiSE-FT) or --soup")

    base, processor, max_length = load_dual_encoder(args.soup[0] if args.soup else (args.start or ft.model))
    if args.soup:
        states = [base.state_dict()] + [load_dual_encoder(p)[0].state_dict() for p in args.soup[1:]]
        mixes = {args.out: mix_state(states, [1.0 / len(states)] * len(states))}
    else:
        start = base.state_dict()
        tuned = load_dual_encoder(args.finetuned)[0].state_dict()
        mixes = {f"{args.out}_a{a:g}": mix_state([start, tuned], [1.0 - a, a]) for a in args.alphas}

    device = resolve_device(cfg.train.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    report, select = {}, None
    if not args.no_validate:
        val = load_val(cfg, ft, excluded_ids(cfg))
        transform = ImageTransform(processor, ft.get("resize", "direct"))
        pad = "max_length" if "siglip" in str(ft.model).lower() else True
        tok = processor.tokenizer
        # look-alike groups come from the starting model, exactly as in qacr.finetune_clip
        start_model = base if not args.soup else load_dual_encoder(args.start or ft.model)[0]
        if not args.soup:
            start_model.load_state_dict(start)
        groups, metrics, select = setup_validation(cfg, ft, start_model.to(device), tok, val, transform, max_length,
                                                   device, dtype, pad)
        report["start"] = metrics
        start_model.to("cpu")
    for name, state in mixes.items():
        base.load_state_dict(state)
        out_dir = runs / name
        base.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)
        if select is not None:
            report[name] = validate(base.to(device), tok, val, transform, max_length, device, dtype, ft, pad, groups)
            log.info("%s: val %s %.4f", name, select, report[name][select])
            base.to("cpu")
        print(f"saved {out_dir}")
    if report:
        best = max((n for n in report if n != "start"), key=lambda n: report[n][select])
        report = {n: {**m, "best": n == best} for n, m in report.items()}
        path = runs / f"{args.out}_val.json"
        path.write_text(json.dumps({"select_metric": select, "mixes": report}, indent=2))
        print(f"best by val {select}: {best} -> {path}")


if __name__ == "__main__":
    main()
