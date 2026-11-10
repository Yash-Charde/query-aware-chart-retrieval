"""Load the YAML config and apply command-line overrides."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


class Config(dict):
    """A dict whose keys can also be read as attributes (cfg.train.lr)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _wrap(obj):
    if isinstance(obj, dict):
        return Config({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj


def apply_overrides(raw: dict, overrides) -> dict:
    """Apply KEY=VALUE overrides such as `train.lr=1e-3` (values parsed as YAML)."""
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override must look like key=value, got {item!r}")
        node = raw
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def load_config(path: str | Path = "configs/default.yaml", overrides=()) -> Config:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return _wrap(apply_overrides(raw, overrides))


def to_plain(cfg) -> dict:
    """Convert a Config back to plain dicts (for saving next to checkpoints)."""
    if isinstance(cfg, dict):
        return {k: to_plain(v) for k, v in cfg.items()}
    if isinstance(cfg, list):
        return [to_plain(v) for v in cfg]
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--set", nargs="*", action="extend", default=[], metavar="KEY=VALUE",
        help="override config values, e.g. --set model.gate=global train.epochs=5",
    )
    return parser
