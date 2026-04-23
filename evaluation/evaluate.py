"""
Evaluation — reproduces Tables 4 and 6 of the paper.

Runs `num_episodes` deterministic rollouts of a trained agent with
sensor noise + disturbances active, and reports:

    success_rate (%)
    mean position error (m)
    mean velocity error (m/s)
    mean fuel used (kg)
    constraint-violation rate (%)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from tqdm import trange

from rocket_rl.environment import make_env, ACTION_DIM


@dataclass
class EvalMetrics:
    successes: int = 0
    position_errors: List[float] = field(default_factory=list)
    velocity_errors: List[float] = field(default_factory=list)
    fuel_used: List[float] = field(default_factory=list)
    violation_rates: List[float] = field(default_factory=list)
    episodes: int = 0

    def update(self, info: Dict):
        self.episodes += 1
        if info.get("landed_success", False):
            self.successes += 1
        self.position_errors.append(info.get("touchdown_position_error_m", float("nan")))
        self.velocity_errors.append(info.get("touchdown_velocity_m_s", float("nan")))
        self.fuel_used.append(info.get("fuel_used_kg", float("nan")))
        viol = info.get("constraint_violation_count", 0)
        steps = max(info.get("step", 1), 1)
        self.violation_rates.append(viol / steps)

    def as_dict(self) -> Dict[str, float]:
        def _m(xs):
            xs = [x for x in xs if np.isfinite(x)]
            return float(np.mean(xs)) if xs else float("nan")
        return {
            "episodes": self.episodes,
            "success_rate": 100.0 * self.successes / max(self.episodes, 1),
            "position_error_m": _m(self.position_errors),
            "velocity_error_m_s": _m(self.velocity_errors),
            "fuel_used_kg": _m(self.fuel_used),
            "violation_rate_pct": 100.0 * _m(self.violation_rates),
        }


def evaluate(
    act_fn: Callable[[np.ndarray], np.ndarray],
    cfg,
    num_episodes: int,
    max_steps: Optional[int] = None,
    seed_offset: int = 10_000,
    desc: str = "Eval",
    reset_between: Optional[Callable[[], None]] = None,
) -> Dict[str, float]:
    """
    Evaluate an action-producing policy.

    Parameters
    ----------
    act_fn     : callable(obs) -> action (deterministic, no exploration noise)
    cfg        : config namespace
    num_episodes: how many episodes to roll out
    reset_between: optional callable invoked before each episode
                   (e.g. to reset adaptive state)
    """
    metrics = EvalMetrics()
    max_steps = max_steps or cfg.training.max_steps_per_episode

    for i in trange(num_episodes, desc=desc, leave=False):
        env = make_env(cfg, seed=cfg.seed + seed_offset + i)
        if reset_between is not None:
            reset_between()
        obs, _ = env.reset()
        info = {}
        for _ in range(max_steps):
            action = act_fn(obs)
            obs, _r, term, trunc, info = env.step(np.asarray(action))
            if term or trunc:
                break
        metrics.update(info)

    return metrics.as_dict()


def build_td3_act_fn(agent):
    def _f(obs):
        return agent.act(obs, noisy=False)
    return _f


def build_aha_td3_act_fn(agent, strategic_period: int):
    """Closure that updates the directive every `strategic_period` calls."""
    state = {"t": 0, "directive": None}

    def _f(obs):
        if state["directive"] is None or state["t"] % strategic_period == 0:
            state["directive"] = agent.strategic_directive(obs, noisy=False)
        state["t"] += 1
        return agent.tactical_action(obs, state["directive"], noisy=False)
    return _f


def reset_aha_state(act_fn_ref: dict):
    """Helper to reset the closure's internal directive counter each episode."""
    act_fn_ref["state"]["t"] = 0
    act_fn_ref["state"]["directive"] = None
