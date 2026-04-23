"""Circular replay buffer for off-policy RL."""
from __future__ import annotations
import numpy as np
import torch
from typing import Tuple


class ReplayBuffer:
    """
    Stores transitions: (obs, directive, action, reward, next_obs, next_directive, done).

    'directive' is the strategic-layer output; for flat (non-hierarchical)
    algorithms like baseline TD3, pass a zero-dim directive (directive_dim=0).
    """

    def __init__(self, capacity: int, obs_dim: int, directive_dim: int, action_dim: int,
                 device: str = "cpu"):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.directive_dim = directive_dim
        self.action_dim = action_dim
        self.device = device

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.directive = np.zeros((capacity, max(directive_dim, 1)), dtype=np.float32)
        self.action = np.zeros((capacity, action_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_directive = np.zeros((capacity, max(directive_dim, 1)), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)

        self.idx = 0
        self.size = 0

    def add(self, obs, directive, action, reward, next_obs, next_directive, done):
        i = self.idx
        self.obs[i] = obs
        self.directive[i, :self.directive_dim] = directive if self.directive_dim > 0 else 0.0
        self.action[i] = action
        self.reward[i, 0] = reward
        self.next_obs[i] = next_obs
        self.next_directive[i, :self.directive_dim] = (
            next_directive if self.directive_dim > 0 else 0.0
        )
        self.done[i, 0] = float(done)
        self.idx = (self.idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        assert self.size > 0, "Cannot sample from empty buffer"
        idxs = np.random.randint(0, self.size, size=batch_size)

        def _t(arr):
            return torch.as_tensor(arr[idxs], device=self.device)

        return (
            _t(self.obs),
            _t(self.directive[:, :max(self.directive_dim, 1)]),
            _t(self.action),
            _t(self.reward),
            _t(self.next_obs),
            _t(self.next_directive[:, :max(self.directive_dim, 1)]),
            _t(self.done),
        )

    def __len__(self):
        return self.size
