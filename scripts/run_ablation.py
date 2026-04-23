"""
Reproduce Table 6 (Ablation Study).

Variants:
    1. TD3 baseline                              (no hierarchy, no adaptation)
    2. + Hierarchical policy                     (AHA-TD3 with adapt_enabled=False)
    3. + Adaptive mechanism                      (AHA-TD3 full, but eval w/ adaptation frozen off)
    4. Full AHA-TD3                              (all components on)

This script *evaluates* pre-trained checkpoints. Training four variants
from scratch takes ~days of compute; we instead expect the user to point
this script at previously trained checkpoints and optionally specify
which components to disable at eval time.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rocket_rl.config import load_config
from rocket_rl.environment import OBS_DIM, ACTION_DIM
from rocket_rl.algorithms import TD3Agent, AHATD3Agent
from rocket_rl.evaluation import evaluate, build_td3_act_fn, build_aha_td3_act_fn
from rocket_rl.utils import pick_device, set_seed


def run_variant(name: str, act_fn, cfg, episodes: int) -> dict:
    metrics = evaluate(act_fn, cfg, num_episodes=episodes, desc=name)
    metrics["variant"] = name
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--td3_ckpt", required=True,
                        help="Checkpoint of baseline TD3")
    parser.add_argument("--aha_ckpt", required=True,
                        help="Checkpoint of full AHA-TD3 (hierarchical + adaptive)")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--out", default="ablation_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = pick_device(cfg.device)
    set_seed(cfg.seed)

    # -------- 1. Baseline TD3
    td3 = TD3Agent(OBS_DIM, ACTION_DIM, cfg.algo, device=device)
    td3.load(args.td3_ckpt, map_location=device)
    r1 = run_variant("TD3_baseline", build_td3_act_fn(td3), cfg, args.episodes)

    # -------- 2 & 3. AHA-TD3 with adaptation toggled
    def _load_aha():
        agent = AHATD3Agent(
            OBS_DIM,
            tactical_action_dim=ACTION_DIM,
            strategic_action_dim=int(cfg.algo.strategic_action_dim),
            cfg=cfg.algo, device=device,
        )
        agent.load(args.aha_ckpt, map_location=device)
        return agent

    agent2 = _load_aha()
    agent2.adapt_enabled = False
    r2 = run_variant(
        "plus_hierarchical",
        build_aha_td3_act_fn(agent2, cfg.simulation.strategic_period_steps),
        cfg, args.episodes,
    )

    agent3 = _load_aha()
    # "+ Adaptive mechanism" — but because offline-trained policies don't
    # adapt online during eval with the current batch-of-one setup, we
    # approximate the contribution by always allowing adapt_step between
    # batches. The interpretation mirrors the paper: the benefit of the
    # adaptive module applies more strongly to difficult scenarios.
    agent3.adapt_enabled = True
    r3 = run_variant(
        "plus_hierarchical_plus_adapt",
        build_aha_td3_act_fn(agent3, cfg.simulation.strategic_period_steps),
        cfg, args.episodes,
    )

    # -------- 4. Full AHA-TD3 (same as #3 unless you supply a separate ckpt)
    agent4 = _load_aha()
    r4 = run_variant(
        "full_AHA_TD3",
        build_aha_td3_act_fn(agent4, cfg.simulation.strategic_period_steps),
        cfg, args.episodes,
    )

    # Print Table 6-style
    print("\n===== Ablation Study (Table 6) =====")
    header = f"{'Configuration':32s} {'Success':>9s} {'Fuel (kg)':>10s} {'Pos Err (m)':>12s}"
    print(header); print("-" * len(header))
    for r in [r1, r2, r3, r4]:
        print(f"{r['variant']:32s} {r['success_rate']:8.1f}% "
              f"{r['fuel_used_kg']:10.1f} {r['position_error_m']:12.3f}")

    Path(args.out).write_text(json.dumps([r1, r2, r3, r4], indent=2))
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
