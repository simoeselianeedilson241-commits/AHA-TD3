"""
Disturbance models (Section V-A):
  - Atmospheric turbulence with altitude-dependent sigma
  - Wind shear events
  - Aerodynamic coefficient multiplicative uncertainty (applied at reset)
  - Thrust execution error (applied per-step)
"""
from __future__ import annotations
import numpy as np


class WindField:
    """
    Altitude-dependent wind with Ornstein-Uhlenbeck turbulence.

    Mean wind is a constant horizontal vector drawn at reset.
    Turbulence sigma scales linearly with altitude between sigma_low
    (at ground) and sigma_high (at `alt_high`).
    """
    def __init__(
        self,
        sigma_low: float = 2.0,
        sigma_high: float = 5.0,
        alt_high: float = 5000.0,
        mean_wind_max: float = 8.0,
        gust_max: float = 15.0,
        correlation_time_s: float = 5.0,
        shear_enabled: bool = True,
        rng: np.random.Generator | None = None,
    ):
        self.sigma_low = sigma_low
        self.sigma_high = sigma_high
        self.alt_high = alt_high
        self.mean_wind_max = mean_wind_max
        self.gust_max = gust_max
        self.tau_c = correlation_time_s
        self.shear_enabled = shear_enabled
        self.rng = rng if rng is not None else np.random.default_rng()

        self.mean_wind = np.zeros(3)
        self.turb = np.zeros(3)
        self.shear_trigger_alt = -1.0
        self.shear_magnitude = 0.0
        self.shear_direction = np.zeros(3)
        self.shear_applied = False

    def reset(self, mean_magnitude: float | None = None):
        if mean_magnitude is None:
            mean_magnitude = self.rng.uniform(0.0, self.mean_wind_max)
        heading = self.rng.uniform(0.0, 2 * np.pi)
        self.mean_wind = np.array([
            mean_magnitude * np.cos(heading),
            mean_magnitude * np.sin(heading),
            0.0,
        ])
        self.turb = np.zeros(3)
        if self.shear_enabled and self.rng.random() < 0.5:
            self.shear_trigger_alt = float(self.rng.uniform(1500.0, 3500.0))
            self.shear_magnitude = float(self.rng.uniform(10.0, 20.0))
            sh_heading = self.rng.uniform(0.0, 2 * np.pi)
            self.shear_direction = np.array([
                np.cos(sh_heading), np.sin(sh_heading), 0.0,
            ])
            self.shear_applied = False
        else:
            self.shear_trigger_alt = -1.0

    def sigma(self, altitude: float) -> float:
        alt = np.clip(altitude, 0.0, self.alt_high)
        frac = alt / self.alt_high
        return self.sigma_low + frac * (self.sigma_high - self.sigma_low)

    def step(self, altitude: float, dt: float) -> np.ndarray:
        # OU process for turbulence
        sig = self.sigma(altitude)
        alpha = np.exp(-dt / self.tau_c)
        noise = self.rng.normal(0.0, sig * np.sqrt(1 - alpha ** 2), size=3)
        noise[2] *= 0.3    # reduced vertical turbulence
        self.turb = alpha * self.turb + noise

        wind = self.mean_wind + self.turb

        # Trigger shear event
        if (
            self.shear_enabled
            and not self.shear_applied
            and self.shear_trigger_alt > 0
            and altitude <= self.shear_trigger_alt
        ):
            wind = wind + self.shear_magnitude * self.shear_direction
            self.shear_applied = True
        return wind


def sample_aero_uncertainty(
    sigma: float = 0.15, rng: np.random.Generator | None = None
) -> float:
    """Uniform ±sigma multiplicative factor on aerodynamic coefficients."""
    rng = rng or np.random.default_rng()
    return 1.0 + rng.uniform(-sigma, sigma)


def sample_thrust_uncertainty(
    sigma: float = 0.02, rng: np.random.Generator | None = None
) -> float:
    """Per-step multiplicative factor on commanded thrust."""
    rng = rng or np.random.default_rng()
    return 1.0 + float(rng.normal(0.0, sigma))
