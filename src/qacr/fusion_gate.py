"""Query-aware fusion of the description view and an image view (our contribution on top of ChartFinder).

For every query, alpha(q) = sigmoid(MLP(BGE query vector)) decides how much to trust
    the description view: cosine(BGE query, BGE Qwen description)        (zs_desc)
    the image view:       cosine(CLIP query, CLIP chart image)           (e.g. fine-tuned Long-CLIP)
Each view's scores are z-scored per query over the whole corpus, then
    score(q, c) = alpha(q) * z_desc(q, c) + (1 - alpha(q)) * z_image(q, c).

Only the gate (about 100k parameters) and a temperature are trained, on the VALIDATION queries of the
training sources: the fine-tuned image model never trained on those charts, so both views behave as
they will on CRBench. A share of them (fusion.holdout) is kept aside for early stopping.

    python -m qacr.fusion_gate --set fusion.image=lcft                   # alpha per query
    python -m qacr.fusion_gate --set fusion.image=lcft fusion.mode=global  # ablation: one alpha

Needs: BGE vectors (query, desc) and the image model's vectors for the training sources
(`python -m qacr.encode.clip --source <s> --set clip.model=runs/<ft>/best clip.name=<image>`).
Output: runs/<run_name>/gate.pt. Evaluate with `python -m qacr.evaluate.run --gates runs/<run_name>/gate.pt`.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import base_parser, load_config, to_plain
from .data.store import ChartStore, QuerySet, excluded_ids
from .io import resolve_device

log = logging.getLogger(__name__)
MODES = ("query", "global", "fixed")


class FusionGate(nn.Module):
    def __init__(self, in_dim: int, mode: str = "query", hidden: int = 128):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"fusion.mode must be one of {MODES}")
        self.mode = mode
        if mode == "query":
            self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)       # starts at alpha = 0.5
        elif mode == "global":
            self.logit = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def alpha(self, hq: torch.Tensor) -> torch.Tensor:
        if self.mode == "query":
            return torch.sigmoid(self.mlp(hq))[:, 0]
        if self.mode == "global":
            return torch.sigmoid(self.logit).expand(hq.shape[0])
        return torch.full((hq.shape[0],), 0.5, device=hq.device)

    def forward(self, hq, z_desc, z_img):
        a = self.alpha(hq)[:, None]
        return a * z_desc + (1 - a) * z_img, a[:, 0]


def zscore(S: torch.Tensor) -> torch.Tensor:
    return (S - S.mean(dim=1, keepdim=True)) / (S.std(dim=1, keepdim=True) + 1e-6)


def view_scores(hq_bge, h_desc, hq_img, h_img, s, e):
    """z-scored description and image scores for queries s:e against all charts."""
    return zscore(hq_bge[s:e] @ h_desc.T), zscore(hq_img[s:e] @ h_img.T)


def gate_scorer(gate: FusionGate, hq_bge, h_desc, hq_img, h_img, device="cpu"):
    """(score_fn, alpha_fn) in the form qacr.evaluate.run expects."""
    gate = gate.to(device).eval()
    t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)  # noqa: E731
    hq_bge, h_desc, hq_img, h_img = t(hq_bge), t(h_desc), t(hq_img), t(h_img)

    @torch.no_grad()
    def score_fn(s, e):
        zd, zi = view_scores(hq_bge, h_desc, hq_img, h_img, s, e)
        return gate(hq_bge[s:e], zd, zi)[0].cpu()

    @torch.no_grad()
    def alpha_fn(s, e, top=None):
        return gate.alpha(hq_bge[s:e]).cpu().numpy()

    return score_fn, alpha_fn


def load_gate(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    gate = FusionGate(ckpt["in_dim"], ckpt["mode"], ckpt["hidden"])
    gate.load_state_dict(ckpt["state_dict"])
    return gate, ckpt


def multi_positive_loss(logits: torch.Tensor, pos_mask: torch.Tensor) -> torch.Tensor:
    lse_all = torch.logsumexp(logits, dim=1)
    lse_pos = torch.logsumexp(logits.masked_fill(~pos_mask, -1e9), dim=1)
    return (lse_all - lse_pos).mean()


def mrr(scores: torch.Tensor, pos_mask: torch.Tensor, depth=100) -> float:
    best = scores.masked_fill(~pos_mask, -1e9).max(dim=1).values
    rank = (scores > best[:, None]).sum(dim=1) + 1
    return float(torch.where(rank <= depth, 1.0 / rank.float(), torch.zeros_like(rank, dtype=torch.float)).mean())


def main(argv=None):
    from .evaluate.run import image_text_vectors

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = base_parser("Train the query-aware fusion gate (description view vs image view)").parse_args(argv)
    cfg = load_config(args.config, args.set)
    fc = cfg.fusion
    torch.manual_seed(int(fc.seed))
    rng = np.random.default_rng(int(fc.seed))
    device = resolve_device(cfg.train.device)

    excluded = excluded_ids(cfg)
    parts = []
    for source in cfg.sources.train:
        store = ChartStore(cfg, [source], "val", excluded, cfg.get("table_field", "table"))
        qs = QuerySet(cfg, [source], "val", store)
        pair = image_text_vectors(cfg, source, fc.image, store, qs)
        if pair is None:
            raise FileNotFoundError(f"no {fc.image} vectors for {source}: run qacr.encode.clip --source {source} "
                                    f"--set clip.model=<model> clip.name={fc.image}")
        parts.append((store, qs, pair))
    # one corpus per source (queries are ranked against their own source's charts, as in validation)
    run_name = fc.get("run_name") or f"fusion_{fc.image}_{fc.mode}"
    in_dim = parts[0][1].H.shape[1]
    gate = FusionGate(in_dim, fc.mode, int(fc.hidden)).to(device)
    t = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)  # noqa: E731

    data = []
    for store, qs, (hq_img, h_img) in parts:
        n = len(qs)
        pos = torch.zeros((n, len(store)), dtype=torch.bool)
        for k, p in enumerate(qs.positives):   # chart indices in this store
            pos[k, p] = True
        hold = rng.random(n) < float(fc.holdout)
        data.append({"hq": t(qs.H), "hd": t(store.H_sem), "hqi": t(hq_img), "hi": t(h_img), "pos": pos.to(device),
                     "train": np.where(~hold)[0], "hold": np.where(hold)[0]})
    log.info("validation queries: %d (train %d / hold-out %d) over %s",
             sum(len(d["train"]) + len(d["hold"]) for d in data), sum(len(d["train"]) for d in data),
             sum(len(d["hold"]) for d in data), ", ".join(cfg.sources.train))

    def evaluate(split):
        out, n = 0.0, 0
        gate.eval()
        with torch.no_grad():
            for d in data:
                ids = d[split]
                for s in range(0, len(ids), 512):
                    b = torch.as_tensor(ids[s:s + 512], device=device)
                    zd, zi = zscore(d["hq"][b] @ d["hd"].T), zscore(d["hqi"][b] @ d["hi"].T)
                    out += mrr(gate(d["hq"][b], zd, zi)[0], d["pos"][b]) * len(b)
                    n += len(b)
        gate.train()
        return out / max(1, n)

    run_dir = Path(cfg.paths.runs) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(to_plain(cfg), indent=2))
    log_path = run_dir / "log.jsonl"
    log_path.write_text("")

    def save(epoch, score):
        torch.save({"state_dict": gate.state_dict(), "in_dim": in_dim, "mode": fc.mode, "hidden": int(fc.hidden),
                    "image": fc.image, "epoch": epoch, "holdout_mrr": score}, run_dir / "gate.pt")

    best = evaluate("hold")
    save(-1, best)
    with open(log_path, "a") as f:
        f.write(json.dumps({"epoch": -1, "holdout_mrr": best, "note": "alpha = 0.5 before training"}) + "\n")
    opt = torch.optim.AdamW(gate.parameters(), lr=float(fc.lr), weight_decay=0.01)
    epochs = int(fc.epochs) if fc.mode != "fixed" else 0
    for epoch in range(epochs):
        losses = []
        for d in data:
            order = rng.permutation(d["train"])
            for s in range(0, len(order), int(fc.batch_size)):
                b = torch.as_tensor(order[s:s + int(fc.batch_size)], device=device)
                zd, zi = zscore(d["hq"][b] @ d["hd"].T), zscore(d["hqi"][b] @ d["hi"].T)
                scores, _ = gate(d["hq"][b], zd, zi)
                loss = multi_positive_loss(scores * gate.log_scale.exp(), d["pos"][b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        score = evaluate("hold")
        with torch.no_grad():
            alpha = float(torch.cat([gate.alpha(d["hq"]) for d in data]).mean())
        with open(log_path, "a") as f:
            f.write(json.dumps({"epoch": epoch, "loss": float(np.mean(losses)), "holdout_mrr": score,
                                "alpha_mean": alpha}) + "\n")
        log.info("epoch %d loss %.4f hold-out MRR %.4f mean alpha %.3f", epoch, np.mean(losses), score, alpha)
        if score > best:
            best = score
            save(epoch, score)
    print(f"best hold-out MRR {best:.4f} -> {run_dir / 'gate.pt'}")
    return run_dir


if __name__ == "__main__":
    main()
