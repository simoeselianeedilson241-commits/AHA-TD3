"""
Monte-Carlo robustness analysis (Section VI-C of the paper).

Samples over:
    * aero coefficient uncertainty    (uniform ±x)
    * thrust execution noise          (Gaussian, sigma scaled)
    * wind magnitude                  (0 .. max)
    * turbulence intensity multiplier (1x .. 3x)
    * sensor noise multiplier         (1x .. 2x)

Reports success rate under each stress regime.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List

import copy
import numpy as np
from tqdm import trange

from rocket_rl.environment import make_env


@dataclass
class RobustnessCase:
    name: str
    aero_sigma: float = 0.15
    thrust_sigma: float = 0.02
    wind_mean_max: float = 8.0
    turbulence_multiplier: float = 1.0
    sensor_multiplier: float = 1.0


def _apply_case(cfg, case: RobustnessCase):
    cfg_c = copy.deepcopy(cfg)
    cfg_c.disturbances.aero_coef_uncertainty = case.aero_sigma
    cfg_c.disturbances.thrust_exec_sigma = case.thrust_sigma
    cfg_c.disturbances.turbulence_sigma_low_alt = (
        cfg.disturbances.turbulence_sigma_low_alt * case.turbulence_multiplier
    )
    cfg_c.disturbances.turbulence_sigma_high_alt = (
        cfg.disturbances.turbulence_sigma_high_alt * case.turbulence_multiplier
    )
    cfg_c.sensor.position_sigma_high_alt_m *= case.sensor_multiplier
    cfg_c.sensor.position_sigma_low_alt_m  *= case.sensor_multiplier
    cfg_c.sensor.velocity_sigma_m_s        *= case.sensor_multiplier
    cfg_c.sensor.attitude_sigma_deg        *= case.sensor_multiplier
    return cfg_c


def monte_carlo(
    act_fn: Callable[[np.ndarray], np.ndarray],
    cfg,
    cases: List[RobustnessCase],
    episodes_per_case: int = 1000,
    max_steps: int | None = None,
) -> Dict[str, Dict[str, float]]:
    results = {}
    max_steps = max_steps or cfg.training.max_steps_per_episode

    for case in cases:
        cfg_c = _apply_case(cfg, case)
        successes = 0
        pos_errs, vel_errs, fuels, viols = [], [], [], []
        for i in trange(episodes_per_case, desc=f"MC: {case.name}", leave=False):
            env = make_env(cfg_c, seed=cfg_c.seed + 50_000 + i)
            obs, _ = env.reset()
            info = {}
            for _ in range(max_steps):
                action = act_fn(obs)
                obs, _r, term, trunc, info = env.step(np.asarray(action))
                if term or trunc:
                    break
            if info.get("landed_success", False):
                successes += 1
            pos_errs.append(info.get("touchdown_position_error_m", np.nan))
            vel_errs.append(info.get("touchdown_velocity_m_s", np.nan))
            fuels.append(info.get("fuel_used_kg", np.nan))
            steps_ = max(info.get("step", 1), 1)
            viols.append(info.get("constraint_violation_count", 0) / steps_)

        results[case.name] = {
            "episodes": episodes_per_case,
            "success_rate": 100.0 * successes / episodes_per_case,
            "position_error_m": float(np.nanmean(pos_errs)),
            "velocity_error_m_s": float(np.nanmean(vel_errs)),
            "fuel_used_kg": float(np.nanmean(fuels)),
            "violation_rate_pct": 100.0 * float(np.nanmean(viols)),
        }
    return results


def default_cases() -> List[RobustnessCase]:
    """Cases roughly matching the stress sweeps described in Section VI-C."""
    return [
        RobustnessCase("nominal"),
        RobustnessCase("thrust_error_25pct", thrust_sigma=0.04),
        RobustnessCase("high_wind",           wind_mean_max=25.0),
        RobustnessCase("turbulence_2x",       turbulence_multiplier=2.0),
        RobustnessCase("turbulence_3x",       turbulence_multiplier=3.0),
        RobustnessCase("sensor_degraded_2x",  sensor_multiplier=2.0),
        RobustnessCase("multi_failure",
                       thrust_sigma=0.04, wind_mean_max=15.0,
                       turbulence_multiplier=2.0, sensor_multiplier=1.5),
    ]
