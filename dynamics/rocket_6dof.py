"""
6-DOF rigid-body rocket dynamics (Section II of the paper).

State vector (18-dim):
    [ x, y, z,                  # inertial position                      (m)
      vx, vy, vz,               # inertial velocity                      (m/s)
      q0, q1, q2, q3,           # body-to-inertial quaternion (q0=scalar)
      wx, wy, wz,               # body-frame angular rate                (rad/s)
      m,                        # vehicle mass                           (kg)
      t_elapsed,                # seconds since ignition
      wind_x, wind_y, wind_z ]  # current wind vector (inertial, m/s)

Control vector (4-dim, tactical):
    [ throttle ∈ [0, 1],        # mapped to [T_min, T_max]
      gimbal_pitch ∈ [-1, 1],   # mapped to [-δ_max, +δ_max]
      gimbal_yaw   ∈ [-1, 1],
      roll_cmd     ∈ [-1, 1] ]  # torque about body-z for roll control

The translational, rotational, mass-flow, and quaternion kinematics
follow Eqs. (2)–(5) of the manuscript.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Tuple


# ---------------------------------------------------------------
# Quaternion utilities (scalar-first convention q = [q0, q1, q2, q3])
# ---------------------------------------------------------------
def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Body-to-inertial rotation matrix."""
    q0, q1, q2, q3 = q
    return np.array([
        [1 - 2 * (q2 * q2 + q3 * q3), 2 * (q1 * q2 - q0 * q3),     2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3),     1 - 2 * (q1 * q1 + q3 * q3), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2),     2 * (q2 * q3 + q0 * q1),     1 - 2 * (q1 * q1 + q2 * q2)],
    ])


def quat_deriv(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """q_dot = 0.5 * Omega(omega) * q   (body-frame angular rate)."""
    wx, wy, wz = omega
    Omega = 0.5 * np.array([
        [ 0.0, -wx, -wy, -wz],
        [ wx,  0.0,  wz, -wy],
        [ wy, -wz,  0.0,  wx],
        [ wz,  wy, -wx,  0.0],
    ])
    return Omega @ q


def quat_tilt_angle(q: np.ndarray) -> float:
    """Angle (rad) between body-z axis and inertial-z axis (up)."""
    R = quat_to_rotmat(q)
    body_z_in_inertial = R[:, 2]
    cos_tilt = np.clip(body_z_in_inertial[2], -1.0, 1.0)
    return float(np.arccos(cos_tilt))


# ---------------------------------------------------------------
# Atmosphere (simple exponential)
# ---------------------------------------------------------------
def atmospheric_density(altitude_m: float) -> float:
    """ISA-like exponential density model (kg/m^3)."""
    return 1.225 * np.exp(-altitude_m / 8500.0)


def gravity(altitude_m: float, g0: float = 9.80665) -> float:
    """Gravity with altitude variation (small correction)."""
    R_earth = 6.371e6
    return g0 * (R_earth / (R_earth + altitude_m)) ** 2


# ---------------------------------------------------------------
# Vehicle parameter container
# ---------------------------------------------------------------
@dataclass
class VehicleParams:
    wet_mass_kg: float
    dry_mass_kg: float
    height_m: float
    diameter_m: float
    thrust_max_N: float
    thrust_min_N: float
    gimbal_max_rad: float
    thrust_rate_max: float
    Isp_s: float
    g0: float
    inertia_diag: np.ndarray
    aero_ref_area_m2: float
    Cd_nominal: float

    @classmethod
    def from_config(cls, v_cfg) -> "VehicleParams":
        return cls(
            wet_mass_kg=float(v_cfg.wet_mass_kg),
            dry_mass_kg=float(v_cfg.dry_mass_kg),
            height_m=float(v_cfg.height_m),
            diameter_m=float(v_cfg.diameter_m),
            thrust_max_N=float(v_cfg.thrust_max_N),
            thrust_min_N=float(v_cfg.thrust_min_N),
            gimbal_max_rad=float(v_cfg.gimbal_max_rad),
            thrust_rate_max=float(v_cfg.thrust_rate_max),
            Isp_s=float(v_cfg.Isp_s),
            g0=float(v_cfg.g0),
            inertia_diag=np.asarray(v_cfg.inertia_diag, dtype=np.float64),
            aero_ref_area_m2=float(v_cfg.aero_ref_area_m2),
            Cd_nominal=float(v_cfg.Cd_nominal),
        )


# ---------------------------------------------------------------
# Continuous-time dynamics
#   x_dot = f(x, u, disturbances)   — Eq. (1)
# ---------------------------------------------------------------
def rocket_dynamics(
    state: np.ndarray,
    control: np.ndarray,
    params: VehicleParams,
    aero_uncertainty: float = 1.0,
    thrust_uncertainty: float = 1.0,
) -> np.ndarray:
    """
    Full 6-DOF equations of motion.

    Parameters
    ----------
    state           : (18,) state vector as described in the module docstring.
    control         : (4,) normalized control [throttle, gim_p, gim_y, roll] in [-1, 1]^3 (throttle in [0,1]).
    params          : VehicleParams
    aero_uncertainty: multiplicative factor on Cd (models the ±15% uncertainty).
    thrust_uncertainty: multiplicative factor on commanded thrust (models 2% execution error).

    Returns
    -------
    (18,) time derivative dx/dt.
    """
    pos = state[0:3]
    vel = state[3:6]
    q   = quat_normalize(state[6:10])
    w   = state[10:13]
    m   = max(state[13], params.dry_mass_kg)      # clip mass at dry mass
    wind = state[15:18]

    # ---- Control decoding -------------------------------------------------
    throttle = np.clip(control[0], 0.0, 1.0)
    gim_p    = np.clip(control[1], -1.0, 1.0) * params.gimbal_max_rad
    gim_y    = np.clip(control[2], -1.0, 1.0) * params.gimbal_max_rad
    roll_cmd = np.clip(control[3], -1.0, 1.0)

    # Thrust magnitude (linear interpolation between min and max)
    T_cmd = params.thrust_min_N + throttle * (params.thrust_max_N - params.thrust_min_N)
    T_mag = T_cmd * thrust_uncertainty

    # Body-frame thrust vector: nominal along +z_body, tilted by gimbal angles
    # Small-angle small-rotation model is adequate for typical gimbal limits.
    thrust_body = T_mag * np.array([
        np.sin(gim_y),
        -np.sin(gim_p),
        np.cos(gim_p) * np.cos(gim_y),
    ])

    # Rotate to inertial frame
    R_bi = quat_to_rotmat(q)
    thrust_inertial = R_bi @ thrust_body

    # ---- Aerodynamics ----------------------------------------------------
    altitude = pos[2]
    rho = atmospheric_density(max(altitude, 0.0))
    v_rel = vel - wind
    speed = np.linalg.norm(v_rel)
    if speed > 1e-6:
        Cd = params.Cd_nominal * aero_uncertainty
        drag_mag = 0.5 * rho * speed * speed * Cd * params.aero_ref_area_m2
        drag_inertial = -drag_mag * (v_rel / speed)
    else:
        drag_inertial = np.zeros(3)

    # ---- Translational EOM ------------------------------------------------
    g = gravity(max(altitude, 0.0), params.g0)
    accel = (thrust_inertial + drag_inertial) / m + np.array([0.0, 0.0, -g])

    # ---- Rotational EOM ---------------------------------------------------
    # Control torques from the gimbaled thrust: lever-arm = vehicle half-height.
    # Gimbal deflection produces a side-thrust component whose moment about the
    # centre of mass rotates the vehicle.
    arm = 0.5 * params.height_m
    T_side_x = T_mag * np.sin(gim_y)     # body-x force
    T_side_y = -T_mag * np.sin(gim_p)    # body-y force
    tau_gimbal = np.array([
        -T_side_y * arm,                 # pitch torque around body-x
        T_side_x  * arm,                 # yaw  torque around body-y
        roll_cmd * 0.05 * params.thrust_max_N * 0.5 * params.diameter_m,  # roll
    ])

    I = params.inertia_diag
    # Euler's equations: I w_dot = tau - w x (I w)
    Iw = I * w
    w_cross_Iw = np.array([
        w[1] * Iw[2] - w[2] * Iw[1],
        w[2] * Iw[0] - w[0] * Iw[2],
        w[0] * Iw[1] - w[1] * Iw[0],
    ])
    w_dot = (tau_gimbal - w_cross_Iw) / I

    # ---- Quaternion kinematics -------------------------------------------
    q_dot = quat_deriv(q, w)

    # ---- Mass flow (Eq. 3) ------------------------------------------------
    mdot = -T_mag / (params.Isp_s * params.g0)
    if m <= params.dry_mass_kg:
        mdot = min(mdot, 0.0)   # prevent negative mass during numerical steps

    # Wind is treated as exogenous; its derivative is handled by the env.
    dwind = np.zeros(3)

    dxdt = np.zeros_like(state)
    dxdt[0:3]   = vel
    dxdt[3:6]   = accel
    dxdt[6:10]  = q_dot
    dxdt[10:13] = w_dot
    dxdt[13]    = mdot
    dxdt[14]    = 1.0
    dxdt[15:18] = dwind
    return dxdt


def rk4_step(
    state: np.ndarray,
    control: np.ndarray,
    params: VehicleParams,
    dt: float,
    aero_uncertainty: float = 1.0,
    thrust_uncertainty: float = 1.0,
) -> np.ndarray:
    """Classic 4th-order Runge-Kutta integrator."""
    k1 = rocket_dynamics(state, control, params, aero_uncertainty, thrust_uncertainty)
    k2 = rocket_dynamics(state + 0.5 * dt * k1, control, params, aero_uncertainty, thrust_uncertainty)
    k3 = rocket_dynamics(state + 0.5 * dt * k2, control, params, aero_uncertainty, thrust_uncertainty)
    k4 = rocket_dynamics(state +       dt * k3, control, params, aero_uncertainty, thrust_uncertainty)
    new_state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    new_state[6:10] = quat_normalize(new_state[6:10])
    return new_state


# ---------------------------------------------------------------
# Constraint checks (Section II-C)
# ---------------------------------------------------------------
def check_constraints(
    state: np.ndarray,
    control: np.ndarray,
    params: VehicleParams,
    q_dyn_max: float = 70000.0,
    omega_max: float = 1.5,
) -> Tuple[bool, dict]:
    """Return (is_violated, violation_dict)."""
    viol = {}
    altitude = state[2]
    vel = state[3:6]
    q = state[6:10]
    omega = state[10:13]
    mass = state[13]

    # Altitude
    if altitude < 0.0:
        viol["altitude"] = -altitude

    # Dynamic pressure
    rho = atmospheric_density(max(altitude, 0.0))
    q_dyn = 0.5 * rho * float(np.dot(vel, vel))
    if q_dyn > q_dyn_max:
        viol["q_dyn"] = q_dyn - q_dyn_max

    # Angular rate saturation
    omega_norm = float(np.linalg.norm(omega))
    if omega_norm > omega_max:
        viol["omega"] = omega_norm - omega_max

    # Fuel exhaustion
    if mass < params.dry_mass_kg:
        viol["fuel"] = params.dry_mass_kg - mass

    # Control bounds (should be applied before integration, but double-check)
    throttle = control[0]
    if throttle < 0.0 or throttle > 1.0:
        viol["throttle"] = abs(throttle - np.clip(throttle, 0.0, 1.0))
    for idx, key in enumerate(["gim_p", "gim_y", "roll"], start=1):
        c = control[idx]
        if c < -1.0 or c > 1.0:
            viol[key] = abs(c - np.clip(c, -1.0, 1.0))

    return (len(viol) > 0), viol
