"""
Unified training loop that supports both baseline TD3 and AHA-TD3.

Usage:
    python -m rocket_rl.training.train --algo aha_td3 --config config/default.yaml
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from tqdm import trange

from rocket_rl.config import load_config, config_to_dict
from rocket_rl.environment import make_env, OBS_DIM, ACTION_DIM
from rocket_rl.algorithms import TD3Agent, AHATD3Agent
from rocket_rl.training import ReplayBuffer
from rocket_rl.utils import JSONLLogger, set_seed, pick_device


def build_agent(algo: str, cfg, device: str):
    if algo == "td3":
        return TD3Agent(OBS_DIM, ACTION_DIM, cfg.algo, device=device)
    elif algo == "aha_td3":
        return AHATD3Agent(
            OBS_DIM,
            tactical_action_dim=ACTION_DIM,
            strategic_action_dim=int(cfg.algo.strategic_action_dim),
            cfg=cfg.algo,
            device=device,
        )
    raise ValueError(f"Unknown algorithm: {algo}")


def run_episode_td3(agent: TD3Agent, env, buf: ReplayBuffer,
                    max_steps: int, warmup: bool) -> Tuple[float, dict]:
    obs, _ = env.reset()
    ep_return = 0.0
    info = {}
    for t in range(max_steps):
        if warmup:
            action = env.action_space.sample() if hasattr(env.action_space, "sample") \
                     else np.random.uniform(-1.0, 1.0, size=ACTION_DIM)
        else:
            action = agent.act(obs, noisy=True)
        next_obs, r, term, trunc, info = env.step(action)
        ep_return += r
        done_flag = term  # only terminal (not truncation) bootstraps from 0
        buf.add(obs, np.zeros(0), action, r, next_obs, np.zeros(0), done_flag)
        obs = next_obs
        if term or trunc:
            break
    return ep_return, info


def run_episode_aha(agent: AHATD3Agent, env, tac_buf: ReplayBuffer, str_buf: ReplayBuffer,
                    max_steps: int, strategic_period: int, warmup: bool
                    ) -> Tuple[float, dict]:
    obs, _ = env.reset()
    directive = agent.strategic_directive(obs, noisy=not warmup)
    ep_return = 0.0
    str_obs_start = obs.copy()
    str_dir_start = directive.copy()
    str_reward = 0.0

    info = {}
    for t in range(max_steps):
        if warmup:
            action = np.random.uniform(-1.0, 1.0, size=ACTION_DIM)
        else:
            action = agent.tactical_action(obs, directive, noisy=True)
        next_obs, r, term, trunc, info = env.step(action)
        ep_return += r
        str_reward += r

        # Update strategic directive every N tactical steps
        need_str_update = ((t + 1) % strategic_period == 0)
        next_directive = (
            agent.strategic_directive(next_obs, noisy=not warmup)
            if need_str_update else directive
        )

        # Tactical transition
        tac_buf.add(obs, directive, action, r, next_obs, next_directive,
                    term)

        # Strategic transition (only at segment boundaries)
        if need_str_update or term or trunc:
            done_flag = term
            str_buf.add(str_obs_start, np.zeros(0), str_dir_start,
                        str_reward, next_obs, np.zeros(0), done_flag)
            str_obs_start = next_obs.copy()
            str_dir_start = next_directive.copy()
            str_reward = 0.0

        # Record tracking error for adaptation window
        tracking_error = float(np.linalg.norm(next_obs[0:3]) + np.linalg.norm(next_obs[3:6]))
        agent.record_tracking(obs, directive, action, next_obs, tracking_error)

        directive = next_directive
        obs = next_obs
        if term or trunc:
            break

    return ep_return, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["td3", "aha_td3"], required=True)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--run_name", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.episodes is not None:
        cfg.training.episodes = args.episodes

    device = pick_device(cfg.device)
    set_seed(cfg.seed)

    # Environment
    env = make_env(cfg, seed=cfg.seed)

    # Agent
    agent = build_agent(args.algo, cfg, device)

    # Buffers
    if args.algo == "td3":
        tac_buf = ReplayBuffer(
            cfg.algo.replay_capacity_tactical,
            OBS_DIM, directive_dim=0, action_dim=ACTION_DIM, device=device,
        )
        str_buf = None
    else:
        tac_buf = ReplayBuffer(
            cfg.algo.replay_capacity_tactical,
            OBS_DIM, directive_dim=int(cfg.algo.strategic_action_dim),
            action_dim=ACTION_DIM, device=device,
        )
        str_buf = ReplayBuffer(
            cfg.algo.replay_capacity_strategic,
            OBS_DIM, directive_dim=0,
            action_dim=int(cfg.algo.strategic_action_dim), device=device,
        )

    # Logging
    run_name = args.run_name or f"{args.algo}_{int(time.time())}"
    run_dir = Path(cfg.training.log_dir) / run_name
    logger = JSONLLogger(run_dir)
    logger.log("config", 0, cfg=config_to_dict(cfg), algo=args.algo)
    print(f"[train] Logging to {run_dir}")

    # Training
    total_env_steps = 0
    best_return = -np.inf

    for ep in trange(cfg.training.episodes, desc=f"Training {args.algo}"):
        warmup = total_env_steps < cfg.algo.warmup_steps

        if args.algo == "td3":
            ep_return, info = run_episode_td3(
                agent, env, tac_buf,
                max_steps=cfg.training.max_steps_per_episode, warmup=warmup,
            )
        else:
            ep_return, info = run_episode_aha(
                agent, env, tac_buf, str_buf,
                max_steps=cfg.training.max_steps_per_episode,
                strategic_period=cfg.simulation.strategic_period_steps,
                warmup=warmup,
            )

        total_env_steps += info.get("step", 0)

        # Updates per episode (off-policy gradient steps)
        if not warmup and len(tac_buf) >= cfg.algo.batch_size:
            updates_per_episode = max(1, info.get("step", 0) // 4)
            for _ in range(updates_per_episode):
                tac_batch = tac_buf.sample(cfg.algo.batch_size)
                if args.algo == "td3":
                    stats = agent.update(tac_batch)
                else:
                    stats = agent.update_tactical(tac_batch)
                    if str_buf is not None and len(str_buf) >= cfg.algo.batch_size:
                        str_batch = str_buf.sample(cfg.algo.batch_size)
                        agent.update_strategic(str_batch)

            # Online adaptation check (AHA only)
            if args.algo == "aha_td3" and agent.should_adapt():
                val_batch = tac_buf.sample(min(128, len(tac_buf)))
                ad_stats = agent.adapt_step(validation_batch=val_batch)
                logger.log("adapt", ep, **ad_stats)

        landed = info.get("landed_success", False)
        logger.log(
            "episode", ep,
            return_=ep_return,
            steps=info.get("step", 0),
            landed=bool(landed),
            position_err=info.get("touchdown_position_error_m", None),
            velocity_err=info.get("touchdown_velocity_m_s", None),
            fuel_used=info.get("fuel_used_kg", None),
            violations=info.get("constraint_violation_count", 0),
        )

        if ep % cfg.training.save_every_episodes == 0 and ep > 0:
            agent.save(str(run_dir / f"ckpt_{ep}.pt"))
        if ep_return > best_return:
            best_return = ep_return
            agent.save(str(run_dir / "best.pt"))

    agent.save(str(run_dir / "final.pt"))
    logger.close()
    print(f"[train] Done. Best return: {best_return:.2f}")


if __name__ == "__main__":
    main()
