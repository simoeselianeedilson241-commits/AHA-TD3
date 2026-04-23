"""
Baseline TD3 (Fujimoto et al., 2018).

This is the flat / non-hierarchical variant used as the ablation reference
in Table 6: 'TD3 baseline'. The hierarchical AHA-TD3 variant lives in
aha_td3.py and reuses the same underlying update rule.
"""
from __future__ import annotations
from copy import deepcopy
from typing import Optional, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rocket_rl.networks import TacticalActor, TwinCritic


class TD3Agent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        cfg,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.device = device

        hidden = tuple(cfg.tactical_hidden)
        # Baseline TD3 has no directive -> directive_dim=0
        self.actor = TacticalActor(obs_dim, directive_dim=0, action_dim=action_dim,
                                   hidden=hidden).to(device)
        self.actor_target = deepcopy(self.actor).to(device)
        for p in self.actor_target.parameters():
            p.requires_grad = False

        self.critic = TwinCritic(obs_dim, directive_dim=0, action_dim=action_dim,
                                 hidden=hidden).to(device)
        self.critic_target = deepcopy(self.critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.policy_noise = cfg.policy_noise
        self.noise_clip = cfg.noise_clip
        self.policy_delay = cfg.policy_delay
        self.exploration_noise = cfg.exploration_noise

        self.total_updates = 0

    # -----------------------------------------------------------
    # Acting
    # -----------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: np.ndarray, noisy: bool = True) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dummy = torch.zeros((obs_t.shape[0], 0), device=self.device)  # empty directive
        action = self.actor(obs_t, dummy).cpu().numpy().squeeze(0)
        if noisy:
            action = action + np.random.normal(0.0, self.exploration_noise, size=action.shape)
        return np.clip(action, -1.0, 1.0)

    # -----------------------------------------------------------
    # Learning
    # -----------------------------------------------------------
    def update(self, batch) -> Dict[str, float]:
        obs, directive, action, reward, next_obs, next_directive, done = batch

        # Target action with smoothing noise (Eq. — target policy smoothing)
        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise
                     ).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_obs, next_directive) + noise).clamp(-1.0, 1.0)

            q1_t, q2_t = self.critic_target(next_obs, next_directive, next_action)
            q_target = reward + (1.0 - done) * self.gamma * torch.min(q1_t, q2_t)

        # Critic loss (Eq. for twin critic update)
        q1, q2 = self.critic(obs, directive, action)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        info = {"critic_loss": float(critic_loss.item())}
        self.total_updates += 1

        # Delayed actor update (Section III-A)
        if self.total_updates % self.policy_delay == 0:
            actor_loss = -self.critic.q1_only(obs, directive,
                                              self.actor(obs, directive)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            info["actor_loss"] = float(actor_loss.item())
            self._soft_update(self.actor, self.actor_target)
            self._soft_update(self.critic, self.critic_target)

        return info

    def _soft_update(self, src: nn.Module, tgt: nn.Module):
        with torch.no_grad():
            for p, p_t in zip(src.parameters(), tgt.parameters()):
                p_t.data.mul_(1 - self.tau)
                p_t.data.add_(self.tau * p.data)

    # -----------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------
    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
        }, path)

    def load(self, path: str, map_location: Optional[str] = None):
        ckpt = torch.load(path, map_location=map_location or self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.actor_target.load_state_dict(ckpt["actor_target"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
