"""
Evaluate a trained policy under nominal conditions (Table 4 row for that algo).

    python scripts/evaluate.py --algo aha_td3 --checkpoint runs/aha_td3/best.pt --episodes 1000
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT.parent))

from rocket_rl.config import load_config
from rocket_rl.environment import OBS_DIM, ACTION_DIM
from rocket_rl.algorithms import TD3Agent, AHATD3Agent
from rocket_rl.evaluation import (
    evaluate, build_td3_act_fn, build_aha_td3_act_fn,
)
from rocket_rl.utils import pick_device, set_seed


def build_act_fn(algo: str, checkpoint: str, cfg, device: str):
    if algo == "td3":
        agent = TD3Agent(OBS_DIM, ACTION_DIM, cfg.algo, device=device)
        agent.load(checkpoint, map_location=device)
        return build_td3_act_fn(agent)
    if algo == "aha_td3":
        agent = AHATD3Agent(
            OBS_DIM,
            tactical_action_dim=ACTION_DIM,
            strategic_action_dim=int(cfg.algo.strategic_action_dim),
            cfg=cfg.algo, device=device,
        )
        agent.load(checkpoint, map_location=device)
        return build_aha_td3_act_fn(agent, cfg.simulation.strategic_period_steps)
    raise ValueError(f"Unknown algo: {algo}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["td3", "aha_td3"], required=True)
    parser.add_argument("--checkpoint", required=True, help="Path to a .pt checkpoint")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg.device)
    set_seed(cfg.seed)

    act_fn = build_act_fn(args.algo, args.checkpoint, cfg, device)
    metrics = evaluate(act_fn, cfg, num_episodes=args.episodes,
                       desc=f"Eval-{args.algo}")

    print("\n===== Evaluation =====")
    print(f"Algorithm           : {args.algo}")
    print(f"Checkpoint          : {args.checkpoint}")
    print(f"Episodes            : {metrics['episodes']}")
    print(f"Success rate        : {metrics['success_rate']:.1f} %")
    print(f"Position error (m)  : {metrics['position_error_m']:.3f}")
    print(f"Velocity error (m/s): {metrics['velocity_error_m_s']:.3f}")
    print(f"Fuel used (kg)      : {metrics['fuel_used_kg']:.1f}")
    print(f"Constraint viol. (%): {metrics['violation_rate_pct']:.2f}")

    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2))
        print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()
