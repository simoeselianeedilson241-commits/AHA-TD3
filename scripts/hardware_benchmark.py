"""
Reproduce Table 5 (Hardware Acceleration Performance Comparison).

Measures:
    * CPU  : batch-size-1 float32 inference on the tactical actor
    * GPU  : batch-size-1 float32 inference (if CUDA available)
    * FPGA : cycle-accurate estimate + Q8.8 output error

Important caveat (mirrors the paper's §V-B):
    The FPGA number is an analytical estimate derived from the systolic-
    array model (200 MHz, 16×16 PEs). To get a bit-accurate number, the
    Vivado / Vitis HLS toolchain and the physical VCU118 board are
    needed. This script reproduces the *analytical* entry of Table 5.
"""
from __future__ import annotations
import argparse
import time
import numpy as np
import torch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rocket_rl.config import load_config
from rocket_rl.environment import OBS_DIM, ACTION_DIM
from rocket_rl.networks import TacticalActor, count_params
from rocket_rl.fpga import FPGAInferenceSimulator, FPGA_CLOCK_HZ


def benchmark_cpu(actor: TacticalActor, obs_t: torch.Tensor, dir_t: torch.Tensor,
                  warmup: int = 200, iters: int = 2000) -> dict:
    actor = actor.cpu().eval()
    obs_cpu = obs_t.cpu()
    dir_cpu = dir_t.cpu()

    with torch.no_grad():
        for _ in range(warmup):
            actor(obs_cpu, dir_cpu)

        t0 = time.perf_counter()
        for _ in range(iters):
            actor(obs_cpu, dir_cpu)
        dt = time.perf_counter() - t0
    latency = dt / iters
    return {
        "platform": "CPU",
        "latency_s": latency,
        "throughput_inf_s": 1.0 / latency,
    }


def benchmark_gpu(actor: TacticalActor, obs_t: torch.Tensor, dir_t: torch.Tensor,
                  warmup: int = 200, iters: int = 2000) -> dict | None:
    if not torch.cuda.is_available():
        return None
    dev = "cuda"
    actor = actor.to(dev).eval()
    obs_gpu = obs_t.to(dev)
    dir_gpu = dir_t.to(dev)

    with torch.no_grad():
        for _ in range(warmup):
            actor(obs_gpu, dir_gpu)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = actor(obs_gpu, dir_gpu)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    latency = dt / iters
    return {
        "platform": "GPU",
        "latency_s": latency,
        "throughput_inf_s": 1.0 / latency,
    }


def benchmark_fpga(actor: TacticalActor, obs_t: torch.Tensor, dir_t: torch.Tensor) -> dict:
    """
    FPGA entry: analytical latency from the systolic-array model +
    numerical Q8.8 output diff from the floating-point reference.
    """
    class _Wrap(torch.nn.Module):
        """Flatten the (obs, directive) → single-input signature for the simulator."""
        def __init__(self, actor_net):
            super().__init__()
            self.net = actor_net.net

        def forward(self, x):
            return self.net(x)

    # Flatten inputs
    actor = actor.cpu().eval()
    wrapped = _Wrap(actor).eval()
    x = torch.cat([obs_t, dir_t], dim=-1)

    sim = FPGAInferenceSimulator(wrapped, device="cpu")
    rep = sim.latency_report()
    diff = sim.output_difference(x)
    return {
        "platform": "FPGA (analytical)",
        "latency_s": rep.total_latency_s,
        "throughput_inf_s": 1.0 / max(rep.total_latency_s, 1e-12),
        "total_cycles": rep.total_cycles,
        "clock_hz": FPGA_CLOCK_HZ,
        "fp_vs_q88_max_abs_diff": diff["max_abs_diff"],
        "fp_vs_q88_mean_abs_diff": diff["mean_abs_diff"],
        "fp_vs_q88_rel_err": diff["relative_error"],
        "layer_report": rep.pretty(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--iters", type=int, default=2000)
    args = parser.parse_args()

    cfg = load_config(args.config)
    directive_dim = int(cfg.algo.strategic_action_dim)
    # Tactical actor [256, 128, 64, 4] — this is the network deployed to FPGA
    actor = TacticalActor(OBS_DIM, directive_dim, ACTION_DIM,
                          hidden=tuple(cfg.algo.tactical_hidden))

    print(f"Tactical actor parameters : {count_params(actor):,}")
    obs_t = torch.randn((1, OBS_DIM))
    dir_t = torch.randn((1, directive_dim))

    print("\n===== Hardware benchmark (Table 5) =====")
    cpu = benchmark_cpu(actor, obs_t, dir_t, iters=args.iters)
    print(f"CPU  : {cpu['latency_s']*1e6:8.1f} μs  ({cpu['throughput_inf_s']:.0f} inf/s)")

    gpu = benchmark_gpu(actor, obs_t, dir_t, iters=args.iters)
    if gpu:
        print(f"GPU  : {gpu['latency_s']*1e6:8.1f} μs  ({gpu['throughput_inf_s']:.0f} inf/s)")
    else:
        print("GPU  : (CUDA not available — skipped)")

    fpga = benchmark_fpga(actor, obs_t, dir_t)
    print(f"FPGA : {fpga['latency_s']*1e6:8.1f} μs  "
          f"({fpga['throughput_inf_s']:.0f} inf/s, analytical)")
    print(fpga["layer_report"])

    speedup_cpu = cpu["latency_s"] / fpga["latency_s"]
    print(f"\nFPGA speedup vs CPU : {speedup_cpu:.1f}x")
    if gpu:
        print(f"FPGA speedup vs GPU : {gpu['latency_s'] / fpga['latency_s']:.1f}x")
    print(f"Q8.8 max abs output diff : {fpga['fp_vs_q88_max_abs_diff']:.3e}")
    print(f"Q8.8 mean abs output diff: {fpga['fp_vs_q88_mean_abs_diff']:.3e}")


if __name__ == "__main__":
    main()
