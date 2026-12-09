"""Fine-tune a CLIP-style dual encoder on our training charts (ChartFinder-style), with optional hard negatives.

ChartFinder is Long-CLIP-L fine-tuned contrastively on charts paired with LLM-written "insights".
This script does the same with our data: each training chart is paired with its Qwen description,
its pseudo-queries, its title/axis text and, if generated, Qwen insights
(`python -m qacr.preprocess.qwen_describe --prompt insight`). CRBench and every training chart that
overlaps with it (data/processed/excluded_charts.txt) are never used.

    python -m qacr.finetune_clip                                              # hard negatives on
    python -m qacr.finetune_clip --set finetune.hard_negatives.enabled=false \\
                                       finetune.run_name=longclip_ft_nohn       # ablation: in-batch only

Hard negatives (finetune.hard_negatives): from `start_epoch` on, every epoch the current model ranks
all training charts for each chart's anchor text (a pseudo-query, else its description). Charts
ranked rank_min..rank_max that are not near-duplicates (perceptual hash within phash_max_distance),
do not share the title, and are not labelled relevant to the anchor become that chart's hard
negatives; `per_query` of them are added to each batch as extra images that only act as negatives.

Output in runs/<run_name>/: best/ (Hugging Face model + processor with the best validation MRR,
usable as clip.model), log.jsonl (per epoch: loss, validation MRR/R@1, hard-negative stats),
config.json. Validation uses the val splits of the training sources, never CRBench.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .config import base_parser, load_config, to_plain
from .data.store import excluded_ids
from .data.text import normalize_title
from .encode.bge import metadata_text
from .encode.clip import ImageTransform, features, load_dual_encoder
from .io import cache_dir, load_charts, load_queries, load_text_cache, resolve_device

log = logging.getLogger(__name__)
TEXT_KINDS = ("query", "desc", "meta", "insight")


# ----------------------------------------------------------------------------- data

class ChartTexts:
    """Charts of some sources/split with every text that may be paired with them."""

    def __init__(self, cfg, sources, split, exclude, limit=None):
        self.ids, self.paths, self.titles, self.srcs = [], [], [], []
        self.texts: list[dict[str, list[str]]] = []
        self.anchor: list[str] = []
        self.queries: list[tuple[str, list[int]]] = []   # (text, positive chart indices) for validation
        for source in sources:
            charts = [c for c in load_charts(cfg, source)
                      if c["split"] == split and c["chart_id"] not in exclude]
            descs = load_text_cache(cfg, source, "qwen_describe", "text")
            insights = load_text_cache(cfg, source, "qwen_insight", "text")
            by_chart: dict[str, list[str]] = {}
            qs = [q for q in load_queries(cfg, source) if q["split"] == split]
            for q in qs:
                for p in q["positives"]:
                    by_chart.setdefault(p, []).append(q["text"])
            start = len(self.ids)
            for c in charts:
                cid = c["chart_id"]
                t = {"query": by_chart.get(cid, []),
                     "desc": [descs[cid]] if descs.get(cid) else [],
                     "meta": [m] if (m := metadata_text(c)) else [],
                     "insight": [s for s in (insights.get(cid) or "").split("\n") if s.strip()]}
                if not any(t.values()):
                    continue
                self.ids.append(cid)
                self.paths.append(c["image_path"])
                self.titles.append(normalize_title(c.get("title") or ""))
                self.srcs.append(source)
                self.texts.append(t)
                self.anchor.append((t["query"] or t["desc"] or t["meta"] or t["insight"])[0])
            index = {cid: i for i, cid in enumerate(self.ids[start:], start)}
            for q in qs:
                pos = [index[p] for p in q["positives"] if p in index]
                if pos:
                    self.queries.append((q["text"], pos))
        if limit:
            keep = list(range(min(limit, len(self.ids))))
            self._subset(keep)
        self.index = {cid: i for i, cid in enumerate(self.ids)}

    def _subset(self, keep):
        k = set(keep)
        remap = {old: new for new, old in enumerate(keep)}
        for name in ("ids", "paths", "titles", "srcs", "texts", "anchor"):
            setattr(self, name, [getattr(self, name)[i] for i in keep])
        self.queries = [(t, [remap[p] for p in pos if p in k]) for t, pos in self.queries]
        self.queries = [(t, pos) for t, pos in self.queries if pos]

    def __len__(self):
        return len(self.ids)

    def sample_text(self, i: int, weights: dict, rng) -> str:
        t = self.texts[i]
        kinds = [k for k in TEXT_KINDS if t[k] and weights.get(k, 0) > 0] or [k for k in TEXT_KINDS if t[k]]
        w = np.array([weights.get(k, 1.0) or 1.0 for k in kinds], dtype=float)
        kind = kinds[rng.choice(len(kinds), p=w / w.sum())]
        return t[kind][rng.integers(len(t[kind]))]

    def relevant_pairs(self) -> set[tuple[int, int]]:
        """(chart, chart) pairs that share a labelled query: never used as each other's negatives."""
        pairs = set()
        for _, pos in self.queries:
            for a in pos:
                for b in pos:
                    if a != b:
                        pairs.add((a, b))
        return pairs


class ImageBatches(torch.utils.data.Dataset):
    """Loads the images of one planned batch (positives then extra negatives) in a worker."""

    def __init__(self, paths, plans, transform):
        self.paths, self.plans, self.transform = paths, plans, transform

    def __len__(self):
        return len(self.plans)

    def __getitem__(self, b):
        from PIL import Image

        idx = self.plans[b]
        arrs, ok = [], []
        for i in idx:
            try:
                with Image.open(self.paths[i]) as im:
                    arrs.append(self.transform(im))
                ok.append(True)
            except Exception:  # noqa: BLE001  (unreadable image: a blank one keeps the batch shape)
                h, w = self.transform.hw
                arrs.append(np.zeros((3, h, w), np.float32))
                ok.append(False)
        return torch.as_tensor(np.stack(arrs)), torch.as_tensor(ok), b


def loader(paths, plans, transform, workers):
    return torch.utils.data.DataLoader(ImageBatches(paths, plans, transform), batch_size=None, shuffle=False,
                                       num_workers=workers, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=False)


# ----------------------------------------------------------------------------- encoding

@torch.no_grad()
def encode_images(model, paths, transform, device, dtype, batch, workers):
    plans = [list(range(s, min(s + batch, len(paths)))) for s in range(0, len(paths), batch)]
    out = np.zeros((len(paths), 0), np.float32)
    chunks = []
    for pix, _, _ in tqdm(loader(paths, plans, transform, workers), total=len(plans), desc="encode images",
                          leave=False):
        with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
            f = features(torch, model.get_image_features(pixel_values=pix.to(device)))
        chunks.append(F.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks) if chunks else out


@torch.no_grad()
def encode_texts(model, tokenizer, texts, max_length, device, dtype, batch=256, pad=True):
    chunks = []
    for s in range(0, len(texts), batch):
        tok = tokenizer(texts[s:s + batch], padding=pad, truncation=True, max_length=max_length,
                        return_tensors="pt").to(device)
        with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
            f = features(torch, model.get_text_features(**tok))
        chunks.append(F.normalize(f.float(), dim=-1).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros((0, 1), np.float32)


# ----------------------------------------------------------------------------- hard negatives

def load_phashes(cfg, data: ChartTexts):
    """64-bit perceptual hashes from cache/<source>/phash.json (written by qacr.data.dedup)."""
    cached = {}
    for source in set(data.srcs):
        path = cache_dir(cfg, source) / "phash.json"
        if path.exists():
            cached.update(json.loads(path.read_text()))
    if not cached:
        return None
    out = np.zeros(len(data), dtype=np.uint64)
    have = np.zeros(len(data), dtype=bool)
    for i, cid in enumerate(data.ids):
        if cached.get(cid) is not None:
            out[i], have[i] = int(cached[cid]), True
    log.info("perceptual hashes for %d of %d training charts", have.sum(), len(data))
    return np.where(have, out, np.uint64(0)), have


def mine_hard_negatives(img: np.ndarray, anchor: np.ndarray, data: ChartTexts, hn, phash, related,
                        device: str) -> tuple[list[np.ndarray], dict]:
    """For each chart, wrong charts the current model ranks rank_min..rank_max for its anchor text."""
    rank_max, rank_min, pool = int(hn.rank_max), int(hn.rank_min), int(hn.get("pool", 10))
    I = torch.as_tensor(img, device=device)
    negs, n_dup, n_title, n_rel = [], 0, 0, 0
    hashes, have = phash if phash is not None else (None, None)
    for s in range(0, len(data), 1024):
        A = torch.as_tensor(anchor[s:s + 1024], device=device)
        top = torch.topk(A @ I.T, k=min(rank_max + 1, len(data)), dim=1).indices.cpu().numpy()
        for r, i in enumerate(range(s, min(s + 1024, len(data)))):
            row = [int(c) for c in top[r] if c != i][rank_min - 1:rank_max]
            keep = []
            for c in row:
                if (i, c) in related:
                    n_rel += 1
                    continue
                if data.titles[i] and data.titles[c] == data.titles[i]:
                    n_title += 1
                    continue
                if hashes is not None and have[i] and have[c]:
                    if int(np.bitwise_count(np.bitwise_xor(hashes[i], hashes[c]))) <= int(hn.phash_max_distance):
                        n_dup += 1
                        continue
                keep.append(c)
                if len(keep) >= pool:
                    break
            negs.append(np.array(keep, dtype=np.int64))
    stats = {"hn/charts_with_negatives": int(sum(len(n) > 0 for n in negs)),
             "hn/skipped_near_duplicate": n_dup, "hn/skipped_same_title": n_title, "hn/skipped_relevant": n_rel}
    return negs, stats


def plan_epoch(n, batch_size, negs, per_query, rng, drop_last=True):
    """Batches of distinct charts, each followed by up to per_query hard negatives per chart."""
    order = rng.permutation(n)
    plans, nb = [], (n // batch_size if drop_last else math.ceil(n / batch_size))
    for b in range(max(1, nb)):
        pos = order[b * batch_size:(b + 1) * batch_size]
        extra: list[int] = []
        if negs is not None and per_query > 0:
            in_batch = set(pos.tolist())
            for i in pos:
                cand = [int(c) for c in negs[i] if c not in in_batch]
                for c in (rng.choice(cand, size=min(per_query, len(cand)), replace=False) if cand else []):
                    if int(c) not in in_batch:
                        extra.append(int(c))
                        in_batch.add(int(c))
        plans.append((pos.tolist(), extra))
    return plans


# ----------------------------------------------------------------------------- validation

def validate(model, tokenizer, data: ChartTexts, transform, max_length, device, dtype, ft, pad) -> dict:
    model.eval()
    img = encode_images(model, data.paths, transform, device, dtype, int(ft.eval_batch_size), int(ft.num_workers))
    q = encode_texts(model, tokenizer, [t for t, _ in data.queries], max_length, device, dtype, pad=pad)
    S = torch.as_tensor(q) @ torch.as_tensor(img).T
    rr, r1 = [], []
    for k, (_, pos) in enumerate(data.queries):
        best = S[k, pos].max()
        rank = int((S[k] > best).sum()) + 1
        rr.append(1.0 / rank if rank <= 100 else 0.0)
        r1.append(float(rank == 1))
    model.train()
    return {"mrr": float(np.mean(rr)), "recall@1": float(np.mean(r1)), "queries": len(rr), "charts": len(data)}


# ----------------------------------------------------------------------------- main

def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = base_parser("Fine-tune a CLIP-style model (Long-CLIP-L by default) on our training charts")
    parser.add_argument("--limit", type=int, default=None, help="use only N training charts (smoke test)")
    parser.add_argument("--max-steps", type=int, default=None, help="stop each epoch after N steps (smoke test)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    ft, hn = cfg.finetune, cfg.finetune.hard_negatives
    rng = np.random.default_rng(int(ft.seed))
    torch.manual_seed(int(ft.seed))
    device = resolve_device(cfg.train.device)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    excluded = excluded_ids(cfg)
    if not excluded:
        log.warning("no excluded_charts.txt found: run `python -m qacr.data.dedup` before real training")
    train = ChartTexts(cfg, cfg.sources.train, "train", excluded, args.limit)
    val = ChartTexts(cfg, cfg.sources.train, "val", excluded)
    if ft.get("val_max_charts") and len(val) > int(ft.val_max_charts):
        keep = sorted(np.random.default_rng(0).choice(len(val), int(ft.val_max_charts), replace=False).tolist())
        val._subset(keep)
    log.info("train: %d charts | val: %d charts, %d queries", len(train), len(val), len(val.queries))

    model, processor, max_length = load_dual_encoder(ft.model)
    model = model.to(device)
    tokenizer = processor.tokenizer
    pad = "max_length" if "siglip" in str(ft.model).lower() else True
    transform = ImageTransform(processor, ft.get("resize", "direct"))
    if ft.get("gradient_checkpointing", True) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    towers = ft.get("train_towers", "both")
    for name, p in model.named_parameters():
        if towers == "text" and name.startswith(("vision_model", "visual_projection")):
            p.requires_grad_(False)
        if towers == "vision" and name.startswith(("text_model", "text_projection")):
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim < 2 or "logit_scale" in n)]
    decay = [p for p in params if all(p is not q for q in no_decay)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(ft.weight_decay)},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=float(ft.lr), betas=(0.9, 0.98), eps=1e-6)
    steps_per_epoch = max(1, len(train) // int(ft.batch_size))
    if args.max_steps:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total = steps_per_epoch * int(ft.epochs)
    warmup = max(1, int(float(ft.warmup_frac) * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    run_dir = Path(cfg.paths.runs) / ft.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(to_plain(cfg), indent=2))
    log_path = run_dir / "log.jsonl"
    log_path.write_text("")

    def write(record):
        with open(log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    # Zero-shot starting point on the validation charts, for the report.
    best = validate(model, tokenizer, val, transform, max_length, device, dtype, ft, pad)
    write({"epoch": -1, **{f"val/{k}": v for k, v in best.items()}})
    log.info("before fine-tuning: val MRR %.4f R@1 %.4f", best["mrr"], best["recall@1"])
    best_mrr = best["mrr"]
    model.save_pretrained(run_dir / "best")
    processor.save_pretrained(run_dir / "best")

    phash = load_phashes(cfg, train) if hn.enabled else None
    related = train.relevant_pairs() if hn.enabled else set()
    negs = None
    model.train()
    for epoch in range(int(ft.epochs)):
        t0, record = time.time(), {"epoch": epoch}
        if hn.enabled and epoch >= int(hn.start_epoch):
            model.eval()
            img = encode_images(model, train.paths, transform, device, dtype, int(ft.eval_batch_size),
                                int(ft.num_workers))
            anc = encode_texts(model, tokenizer, train.anchor, max_length, device, dtype, pad=pad)
            negs, stats = mine_hard_negatives(img, anc, train, hn, phash, related, device)
            record.update(stats)
            model.train()
        plans = plan_epoch(len(train), int(ft.batch_size), negs, int(hn.per_query) if negs is not None else 0, rng)
        plans = plans[:steps_per_epoch]
        texts = [[train.sample_text(i, ft.text_weights, rng) for i in pos] for pos, _ in plans]
        losses, n_extra = [], 0
        for pix, ok, b in tqdm(loader(train.paths, [p + e for p, e in plans], transform, int(ft.num_workers)),
                               total=len(plans), desc=f"epoch {epoch}"):
            pos, extra = plans[b]
            n_pos = len(pos)
            n_extra += len(extra)
            tok = tokenizer(texts[b], padding=pad, truncation=True, max_length=max_length,
                            return_tensors="pt").to(device)
            with torch.autocast(device_type=device, dtype=dtype, enabled=device == "cuda"):
                zi = F.normalize(features(torch, model.get_image_features(pixel_values=pix.to(device))).float(), dim=-1)
                zt = F.normalize(features(torch, model.get_text_features(**tok)).float(), dim=-1)
            scale = model.logit_scale.exp().clamp(max=100.0)
            ok = ok.to(device)
            logits_t2i = scale * zt @ zi.T                     # every image (incl. hard negatives) competes
            logits_t2i = logits_t2i.masked_fill(~ok[None, :], -1e4)
            logits_i2t = scale * zi[:n_pos] @ zt.T             # hard negatives have no paired text
            target = torch.arange(n_pos, device=device)
            loss = 0.5 * (F.cross_entropy(logits_t2i, target) + F.cross_entropy(logits_i2t, target))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(ft.grad_clip))
            opt.step()
            sched.step()
            losses.append(loss.item())
        v = validate(model, tokenizer, val, transform, max_length, device, dtype, ft, pad)
        record.update({"train_loss": float(np.mean(losses)), "hard_negatives_per_batch": n_extra / max(1, len(plans)),
                       "logit_scale": float(model.logit_scale.exp()), "seconds": round(time.time() - t0, 1),
                       **{f"val/{k}": x for k, x in v.items()}})
        write(record)
        log.info("epoch %d loss %.4f val MRR %.4f R@1 %.4f (%.0fs)", epoch, record["train_loss"], v["mrr"],
                 v["recall@1"], record["seconds"])
        if v["mrr"] > best_mrr:
            best_mrr = v["mrr"]
            model.save_pretrained(run_dir / "best")
            processor.save_pretrained(run_dir / "best")
    print(f"best val MRR {best_mrr:.4f} -> {run_dir / 'best'}")
    return run_dir


if __name__ == "__main__":
    main()
