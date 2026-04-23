"""
Monte-Carlo robustness analysis (Section VI-C).

Reproduces the stress tests discussed in the manuscript:
    nominal | thrust ±25% | high-wind | turbulence 2x/3x | sensor 2x | multi-failure

    python scripts/robustness_analysis.py \\
            --algo aha_td3 --checkpoint runs/aha_td3/best.pt --episodes 1000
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
    monte_carlo, default_cases,
    build_td3_act_fn, build_aha_td3_act_fn,
)
from rocket_rl.utils import pick_device, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["td3", "aha_td3"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--episodes", type=int, default=1000,
                        help="Episodes per robustness case")
    parser.add_argument("--out", default="robustness_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg.device)
    set_seed(cfg.seed)

    if args.algo == "td3":
        agent = TD3Agent(OBS_DIM, ACTION_DIM, cfg.algo, device=device)
        agent.load(args.checkpoint, map_location=device)
        act_fn = build_td3_act_fn(agent)
    else:
        agent = AHATD3Agent(
            OBS_DIM,
            tactical_action_dim=ACTION_DIM,
            strategic_action_dim=int(cfg.algo.strategic_action_dim),
            cfg=cfg.algo, device=device,
        )
        agent.load(args.checkpoint, map_location=device)
        act_fn = build_aha_td3_act_fn(agent, cfg.simulation.strategic_period_steps)

    cases = default_cases()
    results = monte_carlo(act_fn, cfg, cases, episodes_per_case=args.episodes)

    # Report
    print("\n===== Robustness Analysis =====")
    header = (f"{'Case':25s} {'Success':>9s} {'Pos Err (m)':>12s} "
              f"{'Fuel (kg)':>10s} {'Viol (%)':>9s}")
    print(header); print("-" * len(header))
    for name, r in results.items():
        print(f"{name:25s} {r['success_rate']:8.1f}% "
              f"{r['position_error_m']:12.3f} "
              f"{r['fuel_used_kg']:10.1f} "
              f"{r['violation_rate_pct']:8.2f}")

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
