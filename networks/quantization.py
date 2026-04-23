"""
Q8.8 fixed-point quantization (Section IV-C / Table 5).

Used to (a) simulate the FPGA deployment's numerical precision and
(b) verify that quantization causes the ~0.7% position-error degradation
reported in the manuscript (0.940 m -> 0.947 m).
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
from copy import deepcopy
from typing import Union

Q_INT_BITS = 8
Q_FRAC_BITS = 8
Q_SCALE = 1 << Q_FRAC_BITS          # 256
Q_MAX = (1 << (Q_INT_BITS + Q_FRAC_BITS - 1)) - 1    # 32767
Q_MIN = -(1 << (Q_INT_BITS + Q_FRAC_BITS - 1))       # -32768
Q_SAT_F = Q_MAX / Q_SCALE           # ~127.996


Tensor = Union[np.ndarray, torch.Tensor]


def quantize_q88(x: Tensor) -> Tensor:
    """Saturate and round x to Q8.8 representable values (still stored as float)."""
    if isinstance(x, torch.Tensor):
        scaled = torch.round(x * Q_SCALE)
        scaled = torch.clamp(scaled, Q_MIN, Q_MAX)
        return scaled / Q_SCALE
    else:
        scaled = np.round(x * Q_SCALE)
        scaled = np.clip(scaled, Q_MIN, Q_MAX)
        return scaled / Q_SCALE


def quantize_module_(module: nn.Module) -> None:
    """In-place quantize all Linear weights/biases to Q8.8 (deployment config)."""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.Linear):
                m.weight.data.copy_(quantize_q88(m.weight.data))
                if m.bias is not None:
                    m.bias.data.copy_(quantize_q88(m.bias.data))


def quantize_module_copy(module: nn.Module) -> nn.Module:
    """Return a quantized copy of the module (leaves original untouched)."""
    new_mod = deepcopy(module)
    quantize_module_(new_mod)
    return new_mod


class Q88ActivationHook:
    """
    Register on each nn.Linear forward hook to also quantize intermediate
    activations, emulating the FPGA's limited-precision datapath.
    """
    def __init__(self):
        self.handles = []

    def attach(self, module: nn.Module):
        for m in module.modules():
            if isinstance(m, nn.Linear):
                h = m.register_forward_hook(self._hook)
                self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @staticmethod
    def _hook(module, inputs, output):
        return quantize_q88(output)


def quantization_error_stats(weights_fp: torch.Tensor) -> dict:
    """Diagnostic: report max / mean absolute error introduced by Q8.8."""
    q = quantize_q88(weights_fp)
    diff = (q - weights_fp).abs()
    return {
        "max_abs_err": float(diff.max().item()),
        "mean_abs_err": float(diff.mean().item()),
        "saturated_frac": float(((weights_fp.abs() > Q_SAT_F).sum().item()) / weights_fp.numel()),
    }
