"""Configuration loading.

Every script takes one or more ``--config`` YAML files (merged left to right)
and any number of ``--set dotted.key=value`` overrides, e.g.::

    python scripts/train.py --config configs/taranet.yaml \
        --config configs/data_kaggle.yaml --set train.epochs=8

The fully resolved config is written into each run directory so every
result can be traced back to the exact settings that produced it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


class Config(dict):
    """A dict with recursive attribute access (``cfg.train.lr``)."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - mirrors normal attribute errors
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self))


def wrap(obj: Any) -> Any:
    if isinstance(obj, dict):
        return Config({k: wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [wrap(v) for v in obj]
    return obj


def deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_override(cfg: dict, override: str) -> None:
    if "=" not in override:
        raise ValueError(f"Override must look like key.sub=value, got: {override!r}")
    dotted, raw_value = override.split("=", 1)
    value = yaml.safe_load(raw_value)
    node = cfg
    parts = dotted.strip().split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def load_config(paths: Iterable[str | Path], overrides: Iterable[str] = ()) -> Config:
    merged: dict = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        merged = deep_merge(merged, data)
    for override in overrides or ():
        apply_override(merged, override)
    return wrap(merged)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(json.loads(json.dumps(cfg)), fh, sort_keys=False)


def add_config_args(parser) -> None:
    parser.add_argument("--config", action="append", required=True,
                        help="YAML config file; may be given several times (merged in order).")
    parser.add_argument("--set", action="append", default=[], dest="overrides",
                        help="Override a config value, e.g. --set train.epochs=5")
