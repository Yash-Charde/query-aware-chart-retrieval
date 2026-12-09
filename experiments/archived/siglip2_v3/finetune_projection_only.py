"""Fine-tune SigLIP2 with explicit V3 Query/Chart/Table triplets.

The CRBench corpus is never read here. Training and checkpoint selection use
only the existing V3 train and validation splits.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from PIL import Image


LOG = logging.getLogger("siglip2-v3")
TASKS = ("query_chart", "chart_chart")
KNOWN_TASKS = {"query_chart", "chart_chart", "chart_table"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--triplets",
        default=os.path.expandvars(
            "/scratch/$USER/chart_data_retrieval_v3/triplets/"
            "v3_siglip2_triplets.parquet"
        ),
    )
    parser.add_argument(
        "--model",
        default="google/siglip2-base-patch16-224",
    )
    parser.add_argument(
        "--output",
        default="runs/siglip2_v3_semantic",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-fraction", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--contrastive-weight", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--train-limit-per-task", type=int, default=0)
    parser.add_argument("--val-limit-per-task", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--disable-gradient-checkpointing", action="store_true")
    parser.add_argument("--check-data-only", action="store_true")
    return parser.parse_args()


def seed_everything(seed, torch=None):
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def limited(frame, limit, seed):
    if not limit or len(frame) <= limit:
        return frame.reset_index(drop=True)
    return frame.sample(n=limit, random_state=seed).reset_index(drop=True)


def load_frames(path, train_limit, val_limit, seed):
    frame = pd.read_parquet(path)
    required = {
        "pair_id",
        "task",
        "split",
        "anchor_id",
        "positive_id",
        "negative_id",
        "anchor_image_path",
        "positive_image_path",
        "negative_image_path",
        "anchor_text",
        "positive_text",
        "negative_text",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Triplet file is missing columns: {sorted(missing)}")

    unknown_tasks = sorted(set(frame["task"].dropna()) - KNOWN_TASKS)
    if unknown_tasks:
        raise ValueError(f"Unknown tasks: {unknown_tasks}")

    frames = {"train": {}, "val": {}}
    for split, limit in (("train", train_limit), ("val", val_limit)):
        for offset, task in enumerate(TASKS):
            subset = frame[
                (frame["split"] == split) & (frame["task"] == task)
            ].copy()
            subset = limited(subset, limit, seed + offset)
            if subset.empty:
                raise ValueError(f"No rows for {split}/{task}")
            frames[split][task] = subset
    return frame, frames


def validate_payloads(frames):
    image_columns = {
        "query_chart": ("positive_image_path", "negative_image_path"),
        "chart_chart": (
            "anchor_image_path",
            "positive_image_path",
            "negative_image_path",
        ),
        "chart_table": ("anchor_image_path",),
    }
    text_columns = {
        "query_chart": ("anchor_text",),
        "chart_chart": (),
        "chart_table": ("positive_text", "negative_text"),
    }

    missing_files = []
    for split in ("train", "val"):
        for task in TASKS:
            frame = frames[split][task]
            for column in image_columns[task]:
                if frame[column].isna().any():
                    raise ValueError(f"Null values in {split}/{task}/{column}")
                for path in frame[column].drop_duplicates():
                    if not Path(str(path)).is_file():
                        missing_files.append(str(path))
                        if len(missing_files) >= 10:
                            break
            for column in text_columns[task]:
                values = frame[column]
                if values.isna().any() or (values.astype(str).str.strip() == "").any():
                    raise ValueError(f"Empty text in {split}/{task}/{column}")

    if missing_files:
        raise FileNotFoundError(
            f"Missing image files; first examples: {missing_files[:10]}"
        )


def frame_summary(all_rows, frames):
    summary = {
        "triplet_file_rows": int(len(all_rows)),
        "selected": {},
    }
    for split in ("train", "val"):
        summary["selected"][split] = {
            task: int(len(frames[split][task])) for task in TASKS
        }
    return summary


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


class TripletDataset:
    """Small wrapper that returns only fields used by one homogeneous task."""

    def __init__(self, frame, task):
        self.frame = frame.reset_index(drop=True)
        self.task = task

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        if self.task == "query_chart":
            return {
                "anchor_text": str(row["anchor_text"]),
                "positive_image_path": str(row["positive_image_path"]),
                "negative_image_path": str(row["negative_image_path"]),
            }
        if self.task == "chart_chart":
            return {
                "anchor_image_path": str(row["anchor_image_path"]),
                "positive_image_path": str(row["positive_image_path"]),
                "negative_image_path": str(row["negative_image_path"]),
            }
        if self.task == "chart_table":
            return {
                "anchor_image_path": str(row["anchor_image_path"]),
                "positive_text": str(row["positive_text"]),
                "negative_text": str(row["negative_text"]),
            }
        raise ValueError(self.task)


def build_loaders(frames, batch_size, num_workers, seed, torch):
    from torch.utils.data import DataLoader

    loaders = {"train": {}, "val": {}}
    for split in ("train", "val"):
        for offset, task in enumerate(TASKS):
            generator = torch.Generator()
            generator.manual_seed(seed + offset + (0 if split == "train" else 1000))
            loaders[split][task] = DataLoader(
                TripletDataset(frames[split][task], task),
                batch_size=batch_size,
                shuffle=(split == "train"),
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True,
                generator=generator,
            )
    return loaders


def normalized_features(features, torch):
    if not torch.is_tensor(features):
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        elif isinstance(features, (tuple, list)):
            features = features[0]
        else:
            raise TypeError(f"Unexpected feature output: {type(features)!r}")
    return torch.nn.functional.normalize(features.float(), dim=-1)


def move_inputs(inputs, device):
    return {key: value.to(device, non_blocking=True) for key, value in inputs.items()}


def load_rgb_images(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


def encode_images(model, processor, paths, device, torch):
    inputs = processor(
        images=load_rgb_images(paths),
        return_tensors="pt",
    )
    features = model.get_image_features(**move_inputs(inputs, device))
    return normalized_features(features, torch)


def encode_texts(model, processor, texts, max_length, device, torch):
    inputs = processor(
        text=list(texts),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    features = model.get_text_features(**move_inputs(inputs, device))
    return normalized_features(features, torch)


def triplet_objective(
    anchor,
    positive,
    negative,
    margin,
    temperature,
    contrastive_weight,
    torch,
):
    positive_similarity = (anchor * positive).sum(dim=-1)
    negative_similarity = (anchor * negative).sum(dim=-1)
    triplet_loss = torch.nn.functional.softplus(
        (negative_similarity - positive_similarity + margin) / temperature
    ).mean()
    labels = torch.arange(anchor.shape[0], device=anchor.device)
    logits = anchor @ positive.transpose(0, 1) / temperature
    contrastive_loss = 0.5 * (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.transpose(0, 1), labels)
    )
    loss = triplet_loss + contrastive_weight * contrastive_loss
    accuracy = (positive_similarity > negative_similarity).float().mean()
    margin_accuracy = (
        positive_similarity > negative_similarity + margin
    ).float().mean()
    gap = (positive_similarity - negative_similarity).mean()
    return loss, accuracy, margin_accuracy, gap


def forward_task(
    task,
    batch,
    model,
    processor,
    max_length,
    margin,
    temperature,
    contrastive_weight,
    device,
    torch,
):
    if task == "query_chart":
        anchor = encode_texts(
            model, processor, batch["anchor_text"], max_length, device, torch
        )
        batch_size = len(batch["anchor_text"])
        image_paths = list(batch["positive_image_path"]) + list(
            batch["negative_image_path"]
        )
        image_features = encode_images(
            model, processor, image_paths, device, torch
        )
        positive, negative = image_features.split(batch_size)

    elif task == "chart_chart":
        batch_size = len(batch["anchor_image_path"])
        image_paths = (
            list(batch["anchor_image_path"])
            + list(batch["positive_image_path"])
            + list(batch["negative_image_path"])
        )
        image_features = encode_images(
            model, processor, image_paths, device, torch
        )
        anchor, positive, negative = image_features.split(batch_size)

    elif task == "chart_table":
        anchor = encode_images(
            model,
            processor,
            list(batch["anchor_image_path"]),
            device,
            torch,
        )
        batch_size = len(batch["anchor_image_path"])
        texts = list(batch["positive_text"]) + list(batch["negative_text"])
        text_features = encode_texts(
            model, processor, texts, max_length, device, torch
        )
        positive, negative = text_features.split(batch_size)

    else:
        raise ValueError(task)

    return triplet_objective(
        anchor,
        positive,
        negative,
        margin,
        temperature,
        contrastive_weight,
        torch,
    )


def autocast_context(device, dtype, torch):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def optimizer_step(
    optimizer,
    scheduler,
    scaler,
    model,
    max_grad_norm,
    torch,
):
    if scaler.is_enabled():
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()


def train_epoch(
    epoch,
    loaders,
    model,
    processor,
    optimizer,
    scheduler,
    scaler,
    args,
    device,
    dtype,
    torch,
):
    # Keep dropout disabled in the frozen backbone. Trainable projection
    # parameters still receive gradients while the module is in eval mode.
    model.eval()
    optimizer.zero_grad(set_to_none=True)

    iterators = {task: iter(loaders[task]) for task in TASKS}
    schedule = [
        task for task in TASKS for _ in range(len(loaders[task]))
    ]
    random.Random(args.seed + epoch).shuffle(schedule)

    totals = {
        task: {"loss": 0.0, "accuracy": 0.0, "margin_accuracy": 0.0,
               "gap": 0.0, "batches": 0}
        for task in TASKS
    }
    started = time.time()
    optimizer_steps = 0

    for batch_index, task in enumerate(schedule):
        batch = next(iterators[task])
        with autocast_context(device, dtype, torch):
            loss, accuracy, margin_accuracy, gap = forward_task(
                task,
                batch,
                model,
                processor,
                args.max_length,
                args.margin,
                args.temperature,
                args.contrastive_weight,
                device,
                torch,
            )
            scaled_loss = loss / args.gradient_accumulation

        scaler.scale(scaled_loss).backward()
        totals[task]["loss"] += float(loss.detach())
        totals[task]["accuracy"] += float(accuracy.detach())
        totals[task]["margin_accuracy"] += float(margin_accuracy.detach())
        totals[task]["gap"] += float(gap.detach())
        totals[task]["batches"] += 1

        should_step = (
            (batch_index + 1) % args.gradient_accumulation == 0
            or batch_index + 1 == len(schedule)
        )
        if should_step:
            optimizer_step(
                optimizer,
                scheduler,
                scaler,
                model,
                args.max_grad_norm,
                torch,
            )
            optimizer_steps += 1

        if (batch_index + 1) % args.log_every == 0:
            elapsed = time.time() - started
            LOG.info(
                "epoch %d batch %d/%d task=%s loss=%.4f acc=%.3f "
                "gap=%.4f optimizer_steps=%d elapsed=%.1fs",
                epoch,
                batch_index + 1,
                len(schedule),
                task,
                float(loss.detach()),
                float(accuracy.detach()),
                float(gap.detach()),
                optimizer_steps,
                elapsed,
            )

    return aggregate_metrics(totals)


def aggregate_metrics(totals):
    output = {}
    for task, values in totals.items():
        count = max(values["batches"], 1)
        output[task] = {
            key: values[key] / count
            for key in ("loss", "accuracy", "margin_accuracy", "gap")
        }
        output[task]["batches"] = values["batches"]
    output["macro_accuracy"] = sum(
        output[task]["accuracy"] for task in TASKS
    ) / len(TASKS)
    output["macro_loss"] = sum(
        output[task]["loss"] for task in TASKS
    ) / len(TASKS)
    return output


def evaluate(
    loaders,
    model,
    processor,
    args,
    device,
    dtype,
    torch,
):
    model.eval()
    totals = {
        task: {"loss": 0.0, "accuracy": 0.0, "margin_accuracy": 0.0,
               "gap": 0.0, "batches": 0}
        for task in TASKS
    }
    with torch.inference_mode():
        for task in TASKS:
            for batch in loaders[task]:
                with autocast_context(device, dtype, torch):
                    loss, accuracy, margin_accuracy, gap = forward_task(
                        task,
                        batch,
                        model,
                        processor,
                        args.max_length,
                        args.margin,
                        args.temperature,
                        args.contrastive_weight,
                        device,
                        torch,
                    )
                totals[task]["loss"] += float(loss)
                totals[task]["accuracy"] += float(accuracy)
                totals[task]["margin_accuracy"] += float(margin_accuracy)
                totals[task]["gap"] += float(gap)
                totals[task]["batches"] += 1
    return aggregate_metrics(totals)


def save_checkpoint(path, model, processor, metadata):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    processor.save_pretrained(path)
    save_json(path / "training_state.json", metadata)


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    seed_everything(args.seed)

    triplet_path = Path(args.triplets)
    if not triplet_path.is_file():
        raise FileNotFoundError(triplet_path)

    all_rows, frames = load_frames(
        triplet_path,
        args.train_limit_per_task,
        args.val_limit_per_task,
        args.seed,
    )
    validate_payloads(frames)
    summary = frame_summary(all_rows, frames)
    print(json.dumps(summary, indent=2))

    if args.check_data_only:
        print("V3 triplet data check passed")
        return

    import torch
    from transformers import AutoModel, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for fine-tuning. Run --check-data-only on CPU."
        )

    seed_everything(args.seed, torch)
    device = torch.device("cuda")
    dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    LOG.info("GPU: %s", torch.cuda.get_device_name(0))
    LOG.info("Autocast dtype: %s", dtype)

    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device)
    model.eval()

    # Preserve the pretrained global retrieval space by freezing both
    # backbones and adapting only their final projection layers.
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable_names = []
    for name, parameter in model.named_parameters():
        if name.startswith(("text_model.head.", "vision_model.head.")):
            parameter.requires_grad = True
            trainable_names.append(name)
    if not trainable_names:
        raise RuntimeError("No SigLIP2 projection parameters were found")
    trainable_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    LOG.info(
        "Training %d projection parameters across %d tensors",
        trainable_count,
        len(trainable_names),
    )

    loaders = build_loaders(
        frames,
        args.batch_size,
        args.num_workers,
        args.seed,
        torch,
    )
    train_batches = sum(len(loaders["train"][task]) for task in TASKS)
    steps_per_epoch = math.ceil(
        train_batches / args.gradient_accumulation
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_fraction)

    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step):
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        remaining = max(total_steps - step, 0)
        denominator = max(total_steps - warmup_steps, 1)
        return remaining / denominator

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(dtype == torch.float16),
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "arguments.json", vars(args))
    save_json(output / "data_summary.json", summary)

    history = []
    best_accuracy = -1.0
    for epoch in range(args.epochs):
        train_metrics = train_epoch(
            epoch,
            loaders["train"],
            model,
            processor,
            optimizer,
            scheduler,
            scaler,
            args,
            device,
            dtype,
            torch,
        )
        validation_metrics = evaluate(
            loaders["val"],
            model,
            processor,
            args,
            device,
            dtype,
            torch,
        )
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        history.append(epoch_record)
        save_json(output / "history.json", history)
        LOG.info("epoch %d metrics: %s", epoch, json.dumps(epoch_record))

        save_checkpoint(
            output / "last",
            model,
            processor,
            epoch_record,
        )
        score = validation_metrics["macro_accuracy"]
        if score > best_accuracy:
            best_accuracy = score
            save_checkpoint(
                output / "best",
                model,
                processor,
                epoch_record,
            )
            LOG.info("new best validation macro accuracy %.4f", score)

    print(f"best validation macro accuracy: {best_accuracy:.4f}")
    print(f"best checkpoint: {output / 'best'}")


if __name__ == "__main__":
    main()
