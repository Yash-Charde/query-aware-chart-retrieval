"""Select the imported ChartQA descriptions used by the group's pipeline."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("smol", "gemma"))
    args = parser.parse_args()
    cache = Path(__file__).resolve().parents[1] / "cache"
    target = cache / "variants" / args.variant / "chartqa"
    if not (target / "qwen_describe.shard0.jsonl").is_file():
        raise FileNotFoundError(target)
    if args.variant == "gemma":
        shared = cache / "variants/smol/chartqa/emb"
        destination = target / "emb"
        destination.mkdir(exist_ok=True)
        for field in ("query", "table"):
            for suffix in ("npy", "ids.json"):
                source = shared / f"{field}.{suffix}"
                link = destination / source.name
                if not source.is_file():
                    raise FileNotFoundError(source)
                if not link.exists() and not link.is_symlink():
                    link.symlink_to(os.path.relpath(source, destination))
    active = cache / "chartqa"
    if active.is_symlink():
        active.unlink()
    elif active.exists():
        raise FileExistsError(f"Refusing to replace a real directory: {active}")
    active.symlink_to(Path("variants") / args.variant / "chartqa", target_is_directory=True)
    print(f"ChartQA variant: {args.variant} -> {active.resolve()}")


if __name__ == "__main__":
    main()
