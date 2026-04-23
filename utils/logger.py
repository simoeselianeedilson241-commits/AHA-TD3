"""Lightweight logging + reproducibility helpers."""
from __future__ import annotations
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Union

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class JSONLLogger:
    """Very small JSON-Lines logger, one event per line."""
    def __init__(self, run_dir: Union[str, Path]):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "events.jsonl"
        self._f = open(self.path, "a", encoding="utf-8")
        self.start_time = time.time()

    def log(self, tag: str, step: int, **kwargs):
        event: Dict = {
            "tag": tag,
            "step": int(step),
            "wall_s": round(time.time() - self.start_time, 3),
        }
        for k, v in kwargs.items():
            if isinstance(v, (np.floating, np.integer)):
                v = v.item()
            if isinstance(v, np.ndarray):
                v = v.tolist()
            event[k] = v
        self._f.write(json.dumps(event) + "\n")
        self._f.flush()

    def close(self):
        try:
            self._f.close()
        except Exception:
            pass

    def __del__(self):
        self.close()


def pick_device(preferred: str = "cuda") -> str:
    if preferred == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"
