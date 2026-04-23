"""
Rocket landing environment (Gymnasium-compatible).

Observation (to the agent, 17-dim — sensor-noised):
    [ rel_x, rel_y, rel_z,            # position rel. to landing pad   (m)
      vx, vy, vz,                     # inertial velocity              (m/s)
      q0, q1, q2, q3,                 # attitude quaternion
      wx, wy, wz,                     # body rates                     (rad/s)
      mass_frac,                      # (m - m_dry) / (m_wet - m_dry) ∈ [0,1]
      t_to_land_est,                  # simple time-to-go estimate     (s)
      tilt_angle,                     # angle from vertical            (rad)
      altitude ]                      # absolute altitude              (m)

Action (tactical, 4-dim):
    [ throttle ∈ [0,1],
      gimbal_pitch ∈ [-1,1],
      gimbal_yaw   ∈ [-1,1],
      roll_cmd     ∈ [-1,1] ]
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Tuple, Dict, Any

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM_AVAILABLE = True
except Exception:
    # Fallback: minimal interface-compatible shim
    _GYM_AVAILABLE = False
    class spaces:
        class Box:
            def __init__(self, low, high, shape, dtype):
                self.low = np.asarray(low) if np.ndim(low) else np.full(shape, low)
                self.high = np.asarray(high) if np.ndim(high) else np.full(shape, high)
                self.shape = shape
                self.dtype = dtype
        Box = Box
    class gym:
        class Env: pass

from rocket_rl.dynamics import (
    VehicleParams, rk4_step, check_constraints,
    quat_tilt_angle, quat_normalize,
    WindField, sample_aero_uncertainty, sample_thrust_uncertainty,
)


OBS_DIM = 17
ACTION_DIM = 4


class RocketLandingEnv(gym.Env):
    """Single-environment 6-DOF rocket landing task."""

    metadata = {"render_modes": []}

    def __init__(self, cfg, seed: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.params = VehicleParams.from_config(cfg.vehicle)

        # RNG
        self._seed_val = seed
        self.rng = np.random.default_rng(seed)

        # Gym spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32
        )

        # Timing
        self.dt = cfg.simulation.dt_inner_s
        self.strategic_period = cfg.simulation.strategic_period_steps
        self.max_steps = int(cfg.simulation.max_episode_time_s / self.dt)

        # Disturbance hook
        self.wind = WindField(
            sigma_low=cfg.disturbances.turbulence_sigma_low_alt,
            sigma_high=cfg.disturbances.turbulence_sigma_high_alt,
            alt_high=max(cfg.init_distribution.altitude_range_m[1], 1.0),
            shear_enabled=cfg.disturbances.wind_shear_enabled,
            rng=self.rng,
        )
        self.aero_sigma = cfg.disturbances.aero_coef_uncertainty
        self.thrust_sigma = cfg.disturbances.thrust_exec_sigma
        self.gimbal_error_deg = cfg.disturbances.gimbal_error_deg

        # Initialize state holders
        self.state = np.zeros(18, dtype=np.float64)
        self.aero_uncertainty = 1.0
        self.step_count = 0
        self.total_fuel_used = 0.0
        self.constraint_violations = 0
        self.prev_throttle = 0.0

    # -----------------------------------------------------------
    # Gym API
    # -----------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._seed_val = seed
            self.rng = np.random.default_rng(seed)
            self.wind.rng = self.rng

        cfg = self.cfg
        init = cfg.init_distribution

        # Sample initial condition from training distribution
        altitude = self.rng.uniform(*init.altitude_range_m)
        x0 = self.rng.uniform(*init.horizontal_offset_m)
        y0 = self.rng.uniform(*init.horizontal_offset_m)
        # Horizontal velocity direction uniform, magnitude in range
        v_h = self.rng.uniform(*init.horizontal_vel_m_s)
        heading = self.rng.uniform(0, 2 * np.pi)
        vx0 = -v_h * np.cos(heading)  # point inward on average
        vy0 = -v_h * np.sin(heading)
        vz0 = self.rng.uniform(*init.vertical_vel_m_s)

        # Initial attitude: small tilt from vertical
        tilt_deg = self.rng.uniform(0.0, init.attitude_deg_range)
        tilt_rad = np.deg2rad(tilt_deg)
        azi = self.rng.uniform(0, 2 * np.pi)
        # Axis-angle -> quaternion
        axis = np.array([np.cos(azi), np.sin(azi), 0.0])
        q0 = np.cos(tilt_rad / 2)
        qxyz = np.sin(tilt_rad / 2) * axis
        quat = np.array([q0, qxyz[0], qxyz[1], qxyz[2]])

        self.state = np.zeros(18, dtype=np.float64)
        self.state[0:3]   = [x0, y0, altitude]
        self.state[3:6]   = [vx0, vy0, vz0]
        self.state[6:10]  = quat_normalize(quat)
        self.state[10:13] = self.rng.normal(0.0, 0.01, size=3)  # small tip-off rates
        self.state[13]    = self.params.wet_mass_kg
        self.state[14]    = 0.0
        self.wind.reset()
        self.state[15:18] = self.wind.step(altitude, self.dt)

        self.aero_uncertainty = sample_aero_uncertainty(self.aero_sigma, self.rng)
        self.step_count = 0
        self.total_fuel_used = 0.0
        self.constraint_violations = 0
        self.prev_throttle = 0.0

        return self._observe(), self._info(extra={"reset": True})

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        assert action.shape[0] == ACTION_DIM, f"Expected action dim {ACTION_DIM}, got {action.shape[0]}"

        # Thrust rate limiting (per-step actuator bandwidth)
        max_dthrottle = self.params.thrust_rate_max * self.dt / (
            self.params.thrust_max_N - self.params.thrust_min_N
        )
        throttle_req = float(np.clip(action[0], 0.0, 1.0))
        throttle = float(np.clip(
            throttle_req, self.prev_throttle - max_dthrottle, self.prev_throttle + max_dthrottle
        ))
        self.prev_throttle = throttle

        # Inject gimbal sensor/execution error (small random offset)
        gim_noise = np.deg2rad(self.gimbal_error_deg)
        clipped_action = np.array([
            throttle,
            np.clip(action[1] + self.rng.normal(0.0, gim_noise / self.params.gimbal_max_rad), -1.0, 1.0),
            np.clip(action[2] + self.rng.normal(0.0, gim_noise / self.params.gimbal_max_rad), -1.0, 1.0),
            np.clip(action[3], -1.0, 1.0),
        ])

        # Wind update
        altitude = self.state[2]
        self.state[15:18] = self.wind.step(max(altitude, 0.0), self.dt)

        # Integration
        thrust_unc = sample_thrust_uncertainty(self.thrust_sigma, self.rng)
        prev_mass = self.state[13]
        self.state = rk4_step(
            self.state, clipped_action, self.params,
            dt=self.dt, aero_uncertainty=self.aero_uncertainty,
            thrust_uncertainty=thrust_unc,
        )
        self.state[13] = max(self.state[13], self.params.dry_mass_kg)
        fuel_burn = max(prev_mass - self.state[13], 0.0)
        self.total_fuel_used += fuel_burn

        self.step_count += 1

        # Constraint check
        violated, viol = check_constraints(self.state, clipped_action, self.params)
        if violated:
            self.constraint_violations += 1

        # Termination
        altitude = self.state[2]
        terminated = False
        truncated = False
        terminal_info: Dict[str, Any] = {}

        # Ground contact
        if altitude <= self.cfg.simulation.ground_altitude_m:
            terminated = True
            terminal_info = self._classify_touchdown()

        # Timeout
        if self.step_count >= self.max_steps:
            truncated = True

        # Reward
        reward = self._compute_reward(clipped_action, violated, terminated, terminal_info)

        info = self._info(extra={
            "constraint_violation": violated,
            "violation_details": viol,
            **terminal_info,
        })
        return self._observe(), float(reward), terminated, truncated, info

    # -----------------------------------------------------------
    # Observation / reward helpers
    # -----------------------------------------------------------
    def _observe(self) -> np.ndarray:
        """Return noised observation (sensor model)."""
        cfg = self.cfg
        s = self.state
        altitude = s[2]
        # Altitude-scheduled position noise
        alt_norm = np.clip(altitude / 5000.0, 0.0, 1.0)
        pos_sigma = (
            cfg.sensor.position_sigma_low_alt_m
            + alt_norm * (cfg.sensor.position_sigma_high_alt_m - cfg.sensor.position_sigma_low_alt_m)
        )
        pos_noise = self.rng.normal(0.0, pos_sigma, size=3)
        vel_noise = self.rng.normal(0.0, cfg.sensor.velocity_sigma_m_s, size=3)

        att_sigma_rad = np.deg2rad(cfg.sensor.attitude_sigma_deg)
        # Simulate attitude noise via small-angle quaternion perturbation
        delta = self.rng.normal(0.0, att_sigma_rad, size=3)
        dq = np.array([1.0, 0.5 * delta[0], 0.5 * delta[1], 0.5 * delta[2]])
        q_meas = quat_normalize(self._quat_mul(s[6:10], dq))

        mass_frac = (s[13] - self.params.dry_mass_kg) / max(
            self.params.wet_mass_kg - self.params.dry_mass_kg, 1e-6
        )

        # Rough time-to-land estimate from current vertical velocity
        vz = s[5]
        if vz < -0.1:
            ttl = max(altitude / (-vz), 0.0)
        else:
            ttl = 60.0  # optimistic cap

        tilt = quat_tilt_angle(q_meas)

        obs = np.array([
            s[0] + pos_noise[0],
            s[1] + pos_noise[1],
            s[2] + pos_noise[2],
            s[3] + vel_noise[0],
            s[4] + vel_noise[1],
            s[5] + vel_noise[2],
            q_meas[0], q_meas[1], q_meas[2], q_meas[3],
            s[10], s[11], s[12],
            mass_frac,
            ttl,
            tilt,
            altitude + pos_noise[2],
        ], dtype=np.float32)
        return obs

    @staticmethod
    def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a0, a1, a2, a3 = a
        b0, b1, b2, b3 = b
        return np.array([
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ])

    def _compute_reward(self, control, violated, terminated, terminal_info):
        cfg = self.cfg.reward
        s = self.state
        # Running cost: fuel, position, velocity, attitude
        throttle = control[0]
        r_fuel = -cfg.w_fuel * throttle

        target = np.zeros(3)
        pos_err = np.linalg.norm(s[0:3] - target)
        r_pos = -cfg.w_position * pos_err

        vel_err = np.linalg.norm(s[3:6])
        r_vel = -cfg.w_velocity * vel_err

        tilt = quat_tilt_angle(s[6:10])
        r_att = -cfg.w_attitude * tilt

        r = r_fuel + r_pos + r_vel + r_att

        if violated:
            r -= cfg.w_constraint

        if terminated:
            if terminal_info.get("landed_success", False):
                r += cfg.terminal_success
            else:
                r += cfg.terminal_crash

        return r

    def _classify_touchdown(self) -> Dict[str, Any]:
        cfg = self.cfg.reward
        s = self.state
        pos_err = float(np.linalg.norm(s[0:2]))
        vel_norm = float(np.linalg.norm(s[3:6]))
        tilt_deg = float(np.rad2deg(quat_tilt_angle(s[6:10])))

        success = (
            pos_err <= cfg.terminal_position_tol_m
            and vel_norm <= cfg.terminal_velocity_tol_m_s
            and tilt_deg <= cfg.terminal_tilt_tol_deg
        )
        return {
            "landed_success": bool(success),
            "touchdown_position_error_m": pos_err,
            "touchdown_velocity_m_s": vel_norm,
            "touchdown_tilt_deg": tilt_deg,
            "fuel_used_kg": float(self.total_fuel_used),
        }

    def _info(self, extra: Optional[Dict] = None) -> Dict[str, Any]:
        info = {
            "step": self.step_count,
            "altitude_m": float(self.state[2]),
            "fuel_used_kg": float(self.total_fuel_used),
            "constraint_violation_count": int(self.constraint_violations),
        }
        if extra:
            info.update(extra)
        return info


def make_env(cfg, seed: Optional[int] = None) -> RocketLandingEnv:
    """Factory — keeps instantiation uniform across scripts."""
    return RocketLandingEnv(cfg, seed=seed)
