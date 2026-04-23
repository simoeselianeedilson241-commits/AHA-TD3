"""Configuration loader — parses YAML into a dot-accessible namespace."""
from __future__ import annotations
import yaml
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Union


def _to_ns(d: Any) -> Any:
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_ns(x) for x in d]
    return d


def load_config(path: Union[str, Path]) -> SimpleNamespace:
    """Load YAML config file and return as nested SimpleNamespace."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _to_ns(raw)


def config_to_dict(ns: SimpleNamespace) -> dict:
    """Convert nested SimpleNamespace back to dict (for logging/JSON)."""
    if isinstance(ns, SimpleNamespace):
        return {k: config_to_dict(v) for k, v in ns.__dict__.items()}
    if isinstance(ns, list):
        return [config_to_dict(x) for x in ns]
    return ns
