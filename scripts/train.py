"""
Top-level training entry point.

Simply delegates to `rocket_rl.training.train.main`. This wrapper exists
so the command line advertised in the README works from the project root:

    python scripts/train.py --algo aha_td3 --episodes 10000
"""
from __future__ import annotations
import sys
from pathlib import Path

# Make sure the package is importable when running `python scripts/train.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT.parent))   # parent of rocket_rl/

from rocket_rl.training.train import main

if __name__ == "__main__":
    main()
