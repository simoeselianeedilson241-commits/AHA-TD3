"""
Project health-check script. Exercises all the torch-free components
end-to-end and imports the torch-dependent modules syntactically.

    python scripts/health_check.py

No training is performed; this finishes in a few seconds. It is meant
to confirm that the repository works on a fresh machine before users
launch the multi-hour training runs.
"""
from __future__ import annotations
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT.parent))


def main():
    print("[1/5] Config loading... ", end="", flush=True)
    from rocket_rl.config import load_config, config_to_dict
    cfg_path = _PROJECT_ROOT / "config" / "default.yaml"
    cfg = load_config(cfg_path)
    assert cfg.vehicle.wet_mass_kg == 5200.0
    print("OK")

    print("[2/5] Dynamics (6-DOF RK4 integration, wind, constraints)... ", end="", flush=True)
    import numpy as np
    from rocket_rl.dynamics import (
        VehicleParams, rk4_step, check_constraints,
        quat_normalize, quat_tilt_angle, WindField,
    )
    params = VehicleParams.from_config(cfg.vehicle)
    state = np.zeros(18)
    state[2] = 5000.0; state[5] = -50.0; state[6] = 1.0
    state[13] = params.wet_mass_kg
    # One RK4 step
    s2 = rk4_step(state, np.array([0.5, 0.0, 0.0, 0.0]), params, dt=0.001)
    assert abs(s2[5] - state[5]) < 1.0    # velocity change small in 1 ms
    v, _ = check_constraints(s2, np.zeros(4), params)
    assert not v
    # Wind field
    wf = WindField(rng=np.random.default_rng(0)); wf.reset()
    w = wf.step(4500.0, 0.001)
    assert w.shape == (3,)
    print("OK")

    print("[3/5] Environment (observation shape, reset, step)... ", end="", flush=True)
    from rocket_rl.environment import make_env, OBS_DIM, ACTION_DIM
    env = make_env(cfg, seed=0)
    obs, info = env.reset()
    assert obs.shape == (OBS_DIM,), f"bad obs shape {obs.shape}"
    for _ in range(50):
        obs, r, term, trunc, info = env.step(np.array([0.4, 0.0, 0.0, 0.0]))
        if term or trunc:
            break
    print("OK")

    print("[4/5] FPGA cycle estimator... ", end="", flush=True)
    from rocket_rl.fpga.inference_simulator import LayerSpec, estimate_network_latency
    tactical = [
        LayerSpec(m=25,  n=256, activation='relu'),
        LayerSpec(m=256, n=128, activation='relu'),
        LayerSpec(m=128, n=64,  activation='relu'),
        LayerSpec(m=64,  n=4,   activation='tanh'),
    ]
    rep = estimate_network_latency(tactical)
    assert 150e-6 < rep.total_latency_s < 400e-6, rep.total_latency_s
    print(f"OK (tactical ≈ {rep.total_latency_s*1e6:.0f} μs, paper: 245 μs)")

    print("[5/5] Torch-dependent imports (networks, algorithms, training)... ", end="", flush=True)
    try:
        import torch   # noqa: F401
    except ImportError:
        print("SKIPPED (torch not installed)")
        print("\n  All torch-free components OK. Install torch to enable "
              "training and FPGA end-to-end inference.")
        return
    from rocket_rl.networks import (
        TacticalActor, StrategicActor, TwinCritic, StrategicCritic,
        count_params, quantize_q88, quantize_module_,
    )
    from rocket_rl.algorithms import TD3Agent, AHATD3Agent
    from rocket_rl.fpga import FPGAInferenceSimulator
    # Instantiate the tactical actor and exercise the end-to-end FPGA sim
    actor = TacticalActor(OBS_DIM, 8, ACTION_DIM, hidden=(256, 128, 64))
    print(f"OK ({count_params(actor):,} tactical actor params)")

    # Quick quantization sanity check
    import torch
    class _Wrap(torch.nn.Module):
        def __init__(self, a): super().__init__(); self.net = a.net
        def forward(self, x): return self.net(x)
    sim = FPGAInferenceSimulator(_Wrap(actor))
    x = torch.randn(1, OBS_DIM + 8)
    diff = sim.output_difference(x)
    print(f"      Q8.8 max output diff: {diff['max_abs_diff']:.2e}")
    print(f"\nAll good. You can now run training:\n"
          f"   python scripts/train.py --algo aha_td3 --episodes 10000")


if __name__ == "__main__":
    main()
