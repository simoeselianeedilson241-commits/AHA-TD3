"""
Actor and critic networks for TD3 and AHA-TD3.

The tactical actor architecture [256, 128, 64, action_dim] is the one that
gets deployed to the FPGA accelerator (Section III-B, Table 2). The
strategic actor [512, 256, 128, directive_dim] operates at 10 Hz.
"""
from __future__ import annotations
from typing import Sequence, List, Tuple
import torch
import torch.nn as nn


def _mlp(sizes: Sequence[int], activation=nn.ReLU, out_activation=None) -> nn.Sequential:
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(activation())
        else:
            if out_activation is not None:
                layers.append(out_activation())
    return nn.Sequential(*layers)


class TacticalActor(nn.Module):
    """
    Deterministic tactical actor.
    Input  : [obs || directive_from_strategic]
    Output : action ∈ [-1, 1]^action_dim   (throttle is later mapped to [0,1])
    Hidden : [256, 128, 64]
    """
    def __init__(self, obs_dim: int, directive_dim: int, action_dim: int,
                 hidden: Sequence[int] = (256, 128, 64)):
        super().__init__()
        self.obs_dim = obs_dim
        self.directive_dim = directive_dim
        self.action_dim = action_dim
        sizes = [obs_dim + directive_dim, *hidden, action_dim]
        self.net = _mlp(sizes, activation=nn.ReLU, out_activation=nn.Tanh)

    def forward(self, obs: torch.Tensor, directive: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, directive], dim=-1)
        return self.net(x)


class StrategicActor(nn.Module):
    """
    Strategic actor (10 Hz) produces a continuous directive vector.
    Hidden : [512, 256, 128]
    """
    def __init__(self, obs_dim: int, directive_dim: int,
                 hidden: Sequence[int] = (512, 256, 128)):
        super().__init__()
        self.obs_dim = obs_dim
        self.directive_dim = directive_dim
        sizes = [obs_dim, *hidden, directive_dim]
        self.net = _mlp(sizes, activation=nn.ReLU, out_activation=nn.Tanh)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class TwinCritic(nn.Module):
    """
    Two Q-networks used together — clipped double Q-learning.
    Input: [obs || directive || action]
    """
    def __init__(self, obs_dim: int, directive_dim: int, action_dim: int,
                 hidden: Sequence[int] = (256, 128, 64)):
        super().__init__()
        in_dim = obs_dim + directive_dim + action_dim
        sizes = [in_dim, *hidden, 1]
        self.q1 = _mlp(sizes)
        self.q2 = _mlp(sizes)

    def forward(self, obs: torch.Tensor, directive: torch.Tensor,
                action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, directive, action], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs: torch.Tensor, directive: torch.Tensor,
                action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, directive, action], dim=-1)
        return self.q1(x)


class StrategicCritic(nn.Module):
    """Critic for the strategic-level MDP (Section III-B)."""
    def __init__(self, obs_dim: int, directive_dim: int,
                 hidden: Sequence[int] = (512, 256, 128)):
        super().__init__()
        in_dim = obs_dim + directive_dim
        sizes = [in_dim, *hidden, 1]
        self.q1 = _mlp(sizes)
        self.q2 = _mlp(sizes)

    def forward(self, obs: torch.Tensor, directive: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, directive], dim=-1)
        return self.q1(x), self.q2(x)

    def q1_only(self, obs: torch.Tensor, directive: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, directive], dim=-1)
        return self.q1(x)


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
