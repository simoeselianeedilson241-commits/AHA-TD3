"""
Software model of the FPGA accelerator pipeline (Section IV-A, IV-B).

Two responsibilities:
  1. Reproduce the fixed-point inference numerically (Q8.8) so we can
     verify how close the deployed policy's outputs are to the
     floating-point ones (Table 5 / §V-B: "Position error increases
     from 0.940 m to 0.947 m").
  2. Provide a cycle-accurate latency *estimate* based on the systolic-
     array performance model described in the paper (16×16 PE array at
     200 MHz, 48 + 16 + 16 cycles per tile).

-------------------------------------------------------------------------
Note on calibration
-------------------------------------------------------------------------
The analytical cycle count here is a *structural lower bound*: it counts
matrix-tile cycles, activation cycles, and per-layer DMA/control
overheads, but it does not model external DDR4 contention, ping-pong
buffer turnover, or the time-multiplexed scheduling between tactical and
strategic networks.  Consequently the analytical number for the tactical
network (~245 μs in Table 2) can only be approached by tuning
``CYCLES_LAYER_OVERHEAD``; the strategic figure (~1.2 ms) additionally
reflects time-multiplexing not captured here.

For the paper's deployment numbers, Vivado post-place-and-route timing
is authoritative.  This estimator is intended as a software check that
the *shape* of the latency (which layer dominates, how it scales with
layer size, etc.) matches expectations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Sequence, TYPE_CHECKING

import numpy as np

# Torch is only needed for the end-to-end inference simulator.  The
# cycle-accurate latency model is pure numpy and does not require torch.
if TYPE_CHECKING:
    import torch
    import torch.nn as nn


# -----------------------------------------------------------------------
# Constants from the manuscript
# -----------------------------------------------------------------------
FPGA_CLOCK_HZ = 200_000_000           # 200 MHz
SYSTOLIC_DIM = 16                     # 16×16 PE array
# Per the manuscript: 48 cycles load, 16 cycles fill, 16 cycles drain per tile
CYCLES_LOAD = 48
CYCLES_FILL = 16
CYCLES_DRAIN = 16
CYCLES_PER_TILE = CYCLES_LOAD + CYCLES_FILL + CYCLES_DRAIN     # 80

# Activation evaluation: tanh via PWL (3 cycles); ReLU (1 cycle)
CYCLES_TANH_PWL = 3
CYCLES_RELU = 1

# Per-layer fixed overhead: weight-tile DMA prefetch stalls, ping-pong
# buffer turnover, and control-FSM state transitions. Tuned so that the
# analytical estimator reproduces the ~245 μs tactical figure reported in
# Table 2. Adjust for a different hardware implementation; the strategic
# figure (1.2 ms in the paper) additionally reflects time-multiplexing
# that is not modelled here.
CYCLES_LAYER_OVERHEAD = 8_600

# Final output serialization onto the flight-computer interface
CYCLES_OUTPUT = 20


@dataclass
class LayerSpec:
    """A fully-connected layer: input dim m -> output dim n."""
    m: int
    n: int
    activation: str = "relu"       # "relu" | "tanh" | "none"


@dataclass
class AcceleratorReport:
    per_layer_cycles: List[int] = field(default_factory=list)
    total_cycles: int = 0
    total_latency_s: float = 0.0
    tiles_total: int = 0

    def pretty(self) -> str:
        lines = [
            f"  total tiles   : {self.tiles_total}",
            f"  total cycles  : {self.total_cycles}",
            f"  total latency : {self.total_latency_s * 1e6:.1f} μs",
            f"  throughput    : {1.0 / max(self.total_latency_s, 1e-12):.0f} inf/s",
        ]
        for i, c in enumerate(self.per_layer_cycles):
            lines.append(f"    layer {i:>2d}: {c} cycles ({c / FPGA_CLOCK_HZ * 1e6:.2f} μs)")
        return "\n".join(lines)


def _tiles_required(m: int, n: int) -> int:
    """Number of 16x16 tiles needed to compute an m x n matmul."""
    tiles_m = (m + SYSTOLIC_DIM - 1) // SYSTOLIC_DIM
    tiles_n = (n + SYSTOLIC_DIM - 1) // SYSTOLIC_DIM
    return tiles_m * tiles_n


def estimate_layer_cycles(layer: LayerSpec) -> int:
    """Cycle count for one layer evaluation on the 16×16 systolic array."""
    tiles = _tiles_required(layer.m, layer.n)
    mm_cycles = tiles * CYCLES_PER_TILE
    if layer.activation == "tanh":
        act_cycles = layer.n * CYCLES_TANH_PWL
    elif layer.activation == "relu":
        act_cycles = layer.n * CYCLES_RELU
    else:
        act_cycles = 0
    return mm_cycles + act_cycles + CYCLES_LAYER_OVERHEAD


def estimate_network_latency(layers: Sequence[LayerSpec]) -> AcceleratorReport:
    """Produce an AcceleratorReport for a feed-forward network."""
    rep = AcceleratorReport()
    total = 0
    for layer in layers:
        c = estimate_layer_cycles(layer)
        rep.per_layer_cycles.append(c)
        total += c
        rep.tiles_total += _tiles_required(layer.m, layer.n)
    total += CYCLES_OUTPUT
    rep.total_cycles = total
    rep.total_latency_s = total / FPGA_CLOCK_HZ
    return rep


# -----------------------------------------------------------------------
# Utilities that convert a Linear-stack module to LayerSpec list
# -----------------------------------------------------------------------
def module_to_layer_specs(module) -> List[LayerSpec]:
    """Walk a `torch.nn.Module` and emit a LayerSpec per Linear layer."""
    import torch.nn as nn    # local import — torch not required at package import time
    specs: List[LayerSpec] = []
    # Walk through children; activation follows each Linear
    last_linear: LayerSpec | None = None
    for m in module.modules():
        if isinstance(m, nn.Linear):
            if last_linear is not None:
                specs.append(last_linear)
            last_linear = LayerSpec(m=m.in_features, n=m.out_features, activation="none")
        elif isinstance(m, nn.ReLU) and last_linear is not None:
            last_linear.activation = "relu"
        elif isinstance(m, nn.Tanh) and last_linear is not None:
            last_linear.activation = "tanh"
    if last_linear is not None:
        specs.append(last_linear)
    return specs


# -----------------------------------------------------------------------
# End-to-end FPGA inference simulator (Q8.8 + cycle-estimate)
# -----------------------------------------------------------------------
class FPGAInferenceSimulator:
    """
    Wraps a trained PyTorch module with:
        * Q8.8 weight + bias + activation quantization
        * cycle-accurate latency estimate reporting

    Use this to compare FPGA-deployment outputs against floating-point.
    """
    def __init__(self, module, device: str = "cpu"):
        # Import torch here so the module-level import stays optional.
        import torch  # noqa: F401
        from rocket_rl.networks.quantization import (
            quantize_q88, quantize_module_copy, Q88ActivationHook,
        )
        self._quantize_q88 = quantize_q88

        self.float_module = module.eval()
        self.quant_module = quantize_module_copy(module).eval().to(device)
        self._hook = Q88ActivationHook()
        self._hook.attach(self.quant_module)
        self.layer_specs = module_to_layer_specs(module)
        self.report = estimate_network_latency(self.layer_specs)
        self.device = device

    def infer_float(self, *args):
        import torch
        with torch.no_grad():
            return self.float_module(*args)

    def infer_fixed(self, *args):
        import torch
        with torch.no_grad():
            qargs = [self._quantize_q88(a) for a in args]
            return self.quant_module(*qargs)

    def output_difference(self, *args) -> dict:
        fp = self.infer_float(*args).cpu()
        fx = self.infer_fixed(*args).cpu()
        diff = (fp - fx).abs()
        return {
            "max_abs_diff": float(diff.max().item()),
            "mean_abs_diff": float(diff.mean().item()),
            "relative_error": float((diff / (fp.abs() + 1e-8)).mean().item()),
        }

    def latency_report(self) -> AcceleratorReport:
        return self.report

    def __del__(self):
        try:
            self._hook.remove()
        except Exception:
            pass
