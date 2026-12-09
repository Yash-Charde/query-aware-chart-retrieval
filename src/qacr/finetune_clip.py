"""Fine-tune a CLIP-style dual encoder on our training charts (ChartFinder-style), with optional hard negatives.

ChartFinder is Long-CLIP-L fine-tuned contrastively on charts paired with LLM-written "insights".
This script does the same with our data: each training chart is paired with its Qwen description,
its pseudo-queries, its title/axis text and, if generated, Qwen insights
(`python -m qacr.preprocess.qwen_describe --prompt insight`) and precise/fuzzy search queries
(`--prompt pquery`). finetune.text_weights sets how often each kind is used. CRBench and every
training chart that overlaps with it (data/processed/excluded_charts.txt) are never used.

    python -m qacr.finetune_clip                                              # hard negatives on
    python -m qacr.finetune_clip --set finetune.hard_negatives.enabled=false \\
                                       finetune.run_name=longclip_ft_nohn       # ablation: in-batch only

Hard negatives (finetune.hard_negatives), two ways to find them (`mine`):
  text   from `start_epoch` on, every epoch the current model ranks all training charts for each
         chart's anchor text (a generated query, else a pseudo-query, else its description); charts
         ranked rank_min..rank_max become that chart's hard negatives.
  image  the chart's visual look-alikes under the starting model (image cosine >= image_min_cos),
         mined once: CRBench picks its distractors the same way.
Either way near-duplicates (perceptual hash within phash_max_distance), charts with the same title,
charts labelled relevant to the same query and re-drawn copies of the same chart (qacr.data.render)
are never negatives; `per_query` of them are added to each batch as extra images that only act as
negatives. A chart and its re-drawn copies are not in-batch negatives of each other either.

Validation uses the val splits of the original training sources, never CRBench or re-drawn charts:
labelled queries (val/mrr) and, if pquery texts exist for the val charts, CRBench-style precise and
fuzzy queries over all val charts (val/style_*) and inside look-alike groups of one target and four
distractors (val/group_top1). finetune.select_metric picks the checkpoint.

Output in runs/<run_name>/: best/ (Hugging Face model + processor with the best validation score,
usable as clip.model), log.jsonl (per epoch: loss, validation metrics, hard-negative stats),
config.json.
"""
from __future__ import annotations

import json
import logging
import math
import re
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
TEXT_KINDS = ("query", "desc", "meta", "insight", "pquery")
ANCHOR_ORDER = ("pquery", "query", "desc", "meta", "insight")   # text used to mine a chart's hard negatives

_INSIGHT_PREFIX = re.compile(
    r"^\s*(?:line\s*\d+\s*|\d+[.)]\s*|[-*\u2022]\s*|\((?:visual|statistics|statistical|task)\)\s*[:.\-\u2013]?\s*"
    r"|(?:visual|statistics|statistical|task)\s*[:\-\u2013]\s*)", re.I)
_PQUERY_LINE = re.compile(r"^\s*(?:\d+[.)]\s*)?\**\s*(precise|fuzzy)\s*\**\s*[:\-\u2013]\s*\**\s*(.+?)\s*$", re.I)


def split_insights(text: str | None) -> list[str]:
    """Qwen insights (one per line) without the numbering or "Visual:" labels it sometimes adds."""
    out = []
    for line in (text or "").splitlines():
        prev = None
        while prev != line:                       # "1. Visual: ...", "Line 2 (statistics): ..."
            prev, line = line, _INSIGHT_PREFIX.sub("", line, count=1).strip()
        if len(line.split()) >= 3:
            out.append(line)
    return out


def parse_pqueries(text: str | None) -> dict[str, str]:
    """{"precise": ..., "fuzzy": ...} from the two-line output of the pquery prompt."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = _PQUERY_LINE.match(line)
        if m and len(m.group(2).split()) >= 3:
            out.setdefault(m.group(1).lower(), m.group(2).strip().strip('"'))
    return out


# ----------------------------------------------------------------------------- data

class ChartTexts:
    """Charts of some sources/split with every text that may be paired with them."""

    def __init__(self, cfg, sources, split, exclude, limit=None):
        self.ids, self.paths, self.titles, self.srcs = [], [], [], []
        self.texts: list[dict[str, list[str]]] = []
        self.anchor: list[str] = []
        self.origins: list[str] = []       # a rendered copy points to the chart it was drawn from
        self.queries: list[tuple[str, list[int]]] = []   # (text, positive chart indices) for validation
        self.style_queries: list[tuple[str, list[int], str]] = []   # generated precise/fuzzy queries
        for source in sources:
            charts = [c for c in load_charts(cfg, source)
                      if c["split"] == split and c["chart_id"] not in exclude]
            descs = load_text_cache(cfg, source, "qwen_describe", "text")
            insights = load_text_cache(cfg, source, "qwen_insight", "text")
            pqueries = load_text_cache(cfg, source, "qwen_pquery", "text")
            by_chart: dict[str, list[str]] = {}
            qs = [q for q in load_queries(cfg, source) if q["split"] == split]
            for q in qs:
                for p in q["positives"]:
                    by_chart.setdefault(p, []).append(q["text"])
            start = len(self.ids)
            for c in charts:
                cid = c["chart_id"]
                pq = parse_pqueries(pqueries.get(cid))
                t = {"query": by_chart.get(cid, []),
                     "desc": [descs[cid]] if descs.get(cid) else [],
                     "meta": [m] if (m := metadata_text(c)) else [],
                     "insight": split_insights(insights.get(cid)),
                     "pquery": [pq[k] for k in ("precise", "fuzzy") if k in pq]}
                if not any(t.values()):
                    continue
                if split != "train":
                    # Generated queries of validation charts are held out as CRBench-style validation queries.
                    for kind in ("precise", "fuzzy"):
                        if kind in pq:
                            self.style_queries.append((pq[kind], [len(self.ids)], kind))
                    t["pquery"] = []
                self.ids.append(cid)
                self.paths.append(c["image_path"])
                self.titles.append(normalize_title(c.get("title") or ""))
                self.srcs.append(source)
                self.origins.append((c.get("metadata") or {}).get("rendered_from") or cid)
                self.texts.append(t)
                self.anchor.append(next(t[k][0] for k in ANCHOR_ORDER if t[k]) if any(t.values()) else "")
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
        for name in ("ids", "paths", "titles", "srcs", "texts", "anchor", "origins"):
            setattr(self, name, [getattr(self, name)[i] for i in keep])
        self.queries = [(t, [remap[p] for p in pos if p in k]) for t, pos in self.queries]
        self.queries = [(t, pos) for t, pos in self.queries if pos]
        self.style_queries = [(t, [remap[p] for p in pos if p in k], kind) for t, pos, kind in self.style_queries]
        self.style_queries = [(t, pos, kind) for t, pos, kind in self.style_queries if pos]

    def __len__(self):
        return len(self.ids)

    def sample_text(self, i: int, weights: dict, rng) -> str:
        t = self.texts[i]
        kinds = [k for k in TEXT_KINDS if t[k] and weights.get(k, 0) > 0] or [k for k in TEXT_KINDS if t[k]]
        w = np.array([weights.get(k, 1.0) or 1.0 for k in kinds], dtype=float)
        kind = kinds[rng.choice(len(kinds), p=w / w.sum())]
        return t[kind][rng.integers(len(t[kind]))]

    def relevant_pairs(self) -> set[tuple[int, int]]:
        """(chart, chart) pairs that share a labelled query, or a chart and its rendered copies
        (same data, so the same answer): never used as each other's negatives."""
        groups = [pos for _, pos in self.queries]
        by_origin: dict[str, list[int]] = {}
        for i, o in enumerate(self.origins):
            by_origin.setdefault(o, []).append(i)
        groups += [g for g in by_origin.values() if len(g) > 1]
        pairs = set()
        for pos in groups:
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
                        device: str, min_sim: float | None = None, rows=None) -> tuple[list[np.ndarray], dict]:
    """For each chart, wrong charts ranked rank_min..rank_max for its anchor.

    anchor = the chart's text vectors: charts the current model confuses with that text (mine: text).
    anchor = the image vectors themselves: the chart's visual look-alikes (mine: image); with min_sim
    only look-alikes at least that similar are kept, as CRBench picks its distractors (cosine >= 0.90).
    rows: only mine for these charts (the others get no negatives).
    """
    rank_max, rank_min, pool = int(hn.rank_max), int(hn.rank_min), int(hn.get("pool", 10))
    I = torch.as_tensor(img, device=device)
    negs = [np.zeros(0, dtype=np.int64) for _ in range(len(data))]
    n_dup = n_title = n_rel = n_low = 0
    hashes, have = phash if phash is not None else (None, None)
    todo = np.arange(len(data)) if rows is None else np.asarray(sorted(rows), dtype=np.int64)
    for s in range(0, len(todo), 1024):
        idx = todo[s:s + 1024]
        A = torch.as_tensor(anchor[idx], device=device)
        vals, top = torch.topk(A @ I.T, k=min(rank_max + 1, len(data)), dim=1)
        vals, top = vals.float().cpu().numpy(), top.cpu().numpy()
        for r, i in enumerate(idx.tolist()):
            row = [(int(c), float(v)) for c, v in zip(top[r], vals[r]) if c != i][rank_min - 1:rank_max]
            keep = []
            for c, v in row:
                if min_sim is not None and v < min_sim:
                    n_low += len(row) - row.index((c, v))
                    break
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
            negs[i] = np.array(keep, dtype=np.int64)
    stats = {"hn/charts_with_negatives": int(sum(len(n) > 0 for n in negs)),
             "hn/skipped_near_duplicate": n_dup, "hn/skipped_same_title": n_title, "hn/skipped_relevant": n_rel}
    if min_sim is not None:
        stats["hn/skipped_below_min_sim"] = n_low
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

def build_groups(img: np.ndarray, data: ChartTexts, phash, related, device: str, size: int = 4,
                 min_cos: float = 0.90) -> dict[int, np.ndarray]:
    """CRBench-style look-alike groups on the validation charts (built once, from the frozen model).

    For every chart with a generated validation query: its `size` most similar other charts by image
    cosine (>= min_cos), leaving out near-duplicates, same-title charts and rendered copies. CRBench
    builds its groups the same way (one target, four distractors at image cosine >= 0.90).
    """
    targets = {pos[0] for _, pos, _ in data.style_queries}
    if not targets:
        return {}
    hn = {"rank_min": 1, "rank_max": 50, "pool": size, "phash_max_distance": 4}
    negs, _ = mine_hard_negatives(img, img, data, _Cfg(hn), phash, related, device, min_sim=min_cos, rows=targets)
    return {i: negs[i] for i in targets if len(negs[i]) == size}


class _Cfg(dict):
    __getattr__ = dict.get


def _rank(scores: torch.Tensor, pos: list[int]) -> int:
    return int((scores > scores[pos].max()).sum()) + 1


def val_metrics(img, q_lab, q_style, data: ChartTexts, groups) -> dict:
    """Labelled validation queries (ChartQA questions, captions) and, if generated, CRBench-style
    precise/fuzzy queries of the validation charts, ranked against every validation chart."""
    I = torch.as_tensor(img)
    out: dict = {"queries": len(data.queries), "charts": len(data)}
    if len(data.queries):
        S = torch.as_tensor(q_lab) @ I.T
        ranks = np.array([_rank(S[k], pos) for k, (_, pos) in enumerate(data.queries)])
        out.update({"mrr": float(np.mean(np.where(ranks <= 100, 1.0 / ranks, 0.0))),
                    "mrr@10": float(np.mean(np.where(ranks <= 10, 1.0 / ranks, 0.0))),
                    "recall@1": float(np.mean(ranks == 1))})
    if len(data.style_queries):
        S = torch.as_tensor(q_style) @ I.T
        ranks = np.array([_rank(S[k], pos) for k, (_, pos, _) in enumerate(data.style_queries)])
        kinds = np.array([kind for _, _, kind in data.style_queries])
        rr = np.where(ranks <= 10, 1.0 / ranks, 0.0)
        ndcg = np.where(ranks <= 10, 1.0 / np.log2(ranks + 1), 0.0)
        out.update({"style_queries": len(ranks), "style_mrr@10": float(rr.mean()),
                    "style_ndcg@10": float(ndcg.mean()), "style_recall@1": float(np.mean(ranks == 1))})
        for kind in ("precise", "fuzzy"):
            if (kinds == kind).any():
                out[f"style_{kind}_ndcg@10"] = float(ndcg[kinds == kind].mean())
        hits = [float(S[k, pos[0]] > S[k, groups[pos[0]]].max())
                for k, (_, pos, _) in enumerate(data.style_queries) if groups and pos[0] in groups]
        if hits:
            out.update({"group_top1": float(np.mean(hits)), "group_queries": len(hits)})
    return out


def encode_val(model, tokenizer, data: ChartTexts, transform, max_length, device, dtype, ft, pad):
    model.eval()
    img = encode_images(model, data.paths, transform, device, dtype, int(ft.eval_batch_size), int(ft.num_workers))
    q_lab = encode_texts(model, tokenizer, [t for t, _ in data.queries], max_length, device, dtype, pad=pad)
    q_style = encode_texts(model, tokenizer, [t for t, _, _ in data.style_queries], max_length, device, dtype,
                           pad=pad)
    model.train()
    return img, q_lab, q_style


def validate(model, tokenizer, data: ChartTexts, transform, max_length, device, dtype, ft, pad,
             groups=None) -> dict:
    return val_metrics(*encode_val(model, tokenizer, data, transform, max_length, device, dtype, ft, pad),
                       data, groups)


def load_val(cfg, ft, excluded) -> ChartTexts:
    """Validation charts: the val splits of the original sources (never rendered copies, never CRBench)."""
    val = ChartTexts(cfg, ft.get("val_sources") or cfg.sources.train, "val", excluded)
    if ft.get("val_max_charts") and len(val) > int(ft.val_max_charts):
        keep = sorted(np.random.default_rng(0).choice(len(val), int(ft.val_max_charts), replace=False).tolist())
        val._subset(keep)
    return val


def setup_validation(cfg, ft, model, tokenizer, val, transform, max_length, device, dtype, pad):
    """Zero-shot validation of the starting model; builds the look-alike groups from its image vectors."""
    img, q_lab, q_style = encode_val(model, tokenizer, val, transform, max_length, device, dtype, ft, pad)
    groups = build_groups(img, val, load_phashes(cfg, val), val.relevant_pairs(), device,
                          min_cos=float(ft.get("val_group_min_cos", 0.90))) if val.style_queries else {}
    metrics = val_metrics(img, q_lab, q_style, val, groups)
    select = ft.get("select_metric") or "mrr"
    if select not in metrics:
        raise SystemExit(f"finetune.select_metric={select} is not available ({sorted(metrics)}); the style_* and "
                         "group_* metrics need generated queries: qacr.preprocess.qwen_describe --prompt pquery "
                         "on the validation charts")
    return groups, metrics, select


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
    train = ChartTexts(cfg, ft.get("sources") or cfg.sources.train, "train", excluded, args.limit)
    val = load_val(cfg, ft, excluded)
    kinds = {k: sum(bool(t[k]) for t in train.texts) for k in TEXT_KINDS}
    log.info("train: %d charts (with text of each kind: %s) | val: %d charts, %d queries, %d generated queries",
             len(train), kinds, len(val), len(val.queries), len(val.style_queries))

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
    groups, best, select = setup_validation(cfg, ft, model, tokenizer, val, transform, max_length, device, dtype, pad)
    write({"epoch": -1, "select_metric": select, **{f"val/{k}": v for k, v in best.items()}})
    log.info("before fine-tuning: val %s %.4f (%s)", select, best[select],
             ", ".join(f"{k} {v:.4f}" for k, v in best.items() if isinstance(v, float)))
    best_score = best[select]
    model.save_pretrained(run_dir / "best")
    processor.save_pretrained(run_dir / "best")

    mine = hn.get("mine", "text") if hn.enabled else None
    if mine not in (None, "text", "image"):
        raise SystemExit("finetune.hard_negatives.mine must be text or image")
    phash = load_phashes(cfg, train) if hn.enabled else None
    related = train.relevant_pairs() if hn.enabled else set()
    negs, fixed = None, None
    if mine == "image":
        # Visual look-alikes under the starting model, mined once (CRBench's notion of a distractor).
        model.eval()
        img0 = encode_images(model, train.paths, transform, device, dtype, int(ft.eval_batch_size), int(ft.num_workers))
        min_sim = hn.get("image_min_cos")
        fixed = mine_hard_negatives(img0, img0, train, hn, phash, related, device,
                                    min_sim=float(min_sim) if min_sim is not None else None)
        del img0
        log.info("look-alike negatives: %s", fixed[1])
    # a chart and its rendered copies show the same data: never in-batch negatives of each other either
    orig_code = np.unique(np.array(train.origins), return_inverse=True)[1]
    model.train()
    for epoch in range(int(ft.epochs)):
        t0, record = time.time(), {"epoch": epoch}
        if hn.enabled and epoch >= int(hn.start_epoch):
            if mine == "image":
                negs, stats = fixed
            else:
                model.eval()
                img = encode_images(model, train.paths, transform, device, dtype, int(ft.eval_batch_size),
                                    int(ft.num_workers))
                anc = encode_texts(model, tokenizer, train.anchor, max_length, device, dtype, pad=pad)
                negs, stats = mine_hard_negatives(img, anc, train, hn, phash, related, device)
                model.train()
            record.update({**stats, "hn/mode": mine})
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
            codes = torch.as_tensor(orig_code[pos + extra], device=device)
            twin = (codes[:n_pos, None] == codes[None, :]) & ~torch.eye(n_pos, len(codes), dtype=torch.bool,
                                                                         device=device)
            if twin.any():
                logits_t2i = logits_t2i.masked_fill(twin, -1e4)
                logits_i2t = logits_i2t.masked_fill(twin[:, :n_pos], -1e4)
            target = torch.arange(n_pos, device=device)
            loss = 0.5 * (F.cross_entropy(logits_t2i, target) + F.cross_entropy(logits_i2t, target))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, float(ft.grad_clip))
            opt.step()
            sched.step()
            losses.append(loss.item())
        v = validate(model, tokenizer, val, transform, max_length, device, dtype, ft, pad, groups)
        record.update({"train_loss": float(np.mean(losses)), "hard_negatives_per_batch": n_extra / max(1, len(plans)),
                       "logit_scale": float(model.logit_scale.exp()), "seconds": round(time.time() - t0, 1),
                       **{f"val/{k}": x for k, x in v.items()}})
        log.info("epoch %d loss %.4f val %s %.4f (%.0fs)", epoch, record["train_loss"], select, v[select],
                 record["seconds"])
        if v[select] > best_score:
            best_score = v[select]
            model.save_pretrained(run_dir / "best")
            processor.save_pretrained(run_dir / "best")
            record["best"] = True
        write(record)
    print(f"best val {select} {best_score:.4f} -> {run_dir / 'best'}")
    return run_dir


if __name__ == "__main__":
    main()
