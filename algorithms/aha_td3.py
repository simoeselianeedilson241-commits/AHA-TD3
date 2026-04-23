"""
Adaptive Hardware-Accelerated TD3 (AHA-TD3) — Section III of the paper.

Three extensions on top of standard TD3:
  1. Hierarchical policy:  strategic actor (10 Hz) + tactical actor (1 kHz)
                           each trained as its own TD3 problem with shared
                           replay-buffer semantics.
  2. Online adaptive mechanism (Section III-C):
                           when recent tracking error exceeds a threshold,
                           the top few layers of the *tactical* actor get a
                           bounded, trust-region-clipped gradient nudge
                           from buffered recent transitions; lower layers
                           stay frozen.  Adaptation is rolled back if it
                           degrades a quick parallel validation.
  3. FPGA-friendly inference (handled in fpga/ and networks/quantization.py;
                              this module only produces the float policy
                              that gets deployed).
"""
from __future__ import annotations
from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rocket_rl.networks import (
    TacticalActor, StrategicActor, TwinCritic, StrategicCritic,
)


# -----------------------------------------------------------------------
# Online-adaptation buffer — rolling window of (obs, action, next_obs, tracking_error)
# -----------------------------------------------------------------------
class AdaptWindow:
    def __init__(self, window_steps: int, obs_dim: int,
                 directive_dim: int, action_dim: int):
        self.cap = window_steps
        self.buf_obs = np.zeros((window_steps, obs_dim), dtype=np.float32)
        self.buf_dir = np.zeros((window_steps, max(directive_dim, 1)), dtype=np.float32)
        self.buf_act = np.zeros((window_steps, action_dim), dtype=np.float32)
        self.buf_next = np.zeros((window_steps, obs_dim), dtype=np.float32)
        self.buf_err = np.zeros((window_steps,), dtype=np.float32)
        self.idx = 0
        self.size = 0

    def add(self, obs, directive, action, next_obs, err):
        i = self.idx
        self.buf_obs[i] = obs
        self.buf_dir[i, :directive.shape[0]] = directive if directive.size else 0.0
        self.buf_act[i] = action
        self.buf_next[i] = next_obs
        self.buf_err[i] = err
        self.idx = (self.idx + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def mean_err(self) -> float:
        return float(self.buf_err[:self.size].mean()) if self.size > 0 else 0.0

    def to_tensors(self, device):
        n = self.size
        return (
            torch.as_tensor(self.buf_obs[:n], device=device),
            torch.as_tensor(self.buf_dir[:n], device=device),
            torch.as_tensor(self.buf_act[:n], device=device),
            torch.as_tensor(self.buf_next[:n], device=device),
        )


class AHATD3Agent:
    """
    Hierarchical + adaptive TD3 agent.

    Parameters
    ----------
    obs_dim             : observation dimensionality
    tactical_action_dim : 4 for [throttle, gim_p, gim_y, roll]
    strategic_action_dim: 8 for the high-level directive
    cfg                 : cfg.algo section from YAML
    """
    def __init__(
        self,
        obs_dim: int,
        tactical_action_dim: int,
        strategic_action_dim: int,
        cfg,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.tactical_action_dim = tactical_action_dim
        self.strategic_action_dim = strategic_action_dim
        self.cfg = cfg
        self.device = device

        # -------- Tactical networks --------
        tac_hidden = tuple(cfg.tactical_hidden)
        self.tactical_actor = TacticalActor(
            obs_dim, strategic_action_dim, tactical_action_dim, hidden=tac_hidden
        ).to(device)
        self.tactical_actor_target = deepcopy(self.tactical_actor).to(device)
        for p in self.tactical_actor_target.parameters():
            p.requires_grad = False

        self.tactical_critic = TwinCritic(
            obs_dim, strategic_action_dim, tactical_action_dim, hidden=tac_hidden
        ).to(device)
        self.tactical_critic_target = deepcopy(self.tactical_critic).to(device)
        for p in self.tactical_critic_target.parameters():
            p.requires_grad = False

        # -------- Strategic networks --------
        strat_hidden = tuple(cfg.strategic_hidden)
        self.strategic_actor = StrategicActor(
            obs_dim, strategic_action_dim, hidden=strat_hidden
        ).to(device)
        self.strategic_actor_target = deepcopy(self.strategic_actor).to(device)
        for p in self.strategic_actor_target.parameters():
            p.requires_grad = False

        self.strategic_critic = StrategicCritic(
            obs_dim, strategic_action_dim, hidden=strat_hidden
        ).to(device)
        self.strategic_critic_target = deepcopy(self.strategic_critic).to(device)
        for p in self.strategic_critic_target.parameters():
            p.requires_grad = False

        # Optimizers
        self.tac_actor_opt  = torch.optim.Adam(self.tactical_actor.parameters(),  lr=cfg.actor_lr)
        self.tac_critic_opt = torch.optim.Adam(self.tactical_critic.parameters(), lr=cfg.critic_lr)
        self.str_actor_opt  = torch.optim.Adam(self.strategic_actor.parameters(), lr=cfg.actor_lr)
        self.str_critic_opt = torch.optim.Adam(self.strategic_critic.parameters(), lr=cfg.critic_lr)

        # Hyperparameters
        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.policy_noise = cfg.policy_noise
        self.noise_clip = cfg.noise_clip
        self.policy_delay = cfg.policy_delay
        self.exploration_noise = cfg.exploration_noise

        # Adaptation state
        self.adapt_enabled = bool(cfg.adapt_enabled)
        self.adapt_lr = cfg.adapt_lr
        self.adapt_threshold = cfg.adapt_threshold
        self.adapt_trust_region = cfg.adapt_trust_region
        self.adapt_frozen_layers = int(cfg.adapt_frozen_layers)
        self.adapt_cooldown_steps = int(cfg.adapt_cooldown_steps)
        self._adapt_cooldown_ctr = 0
        self.adapt_window = AdaptWindow(
            window_steps=int(cfg.adapt_window_steps),
            obs_dim=obs_dim, directive_dim=strategic_action_dim,
            action_dim=tactical_action_dim,
        )
        self._base_tactical_state = deepcopy(self.tactical_actor.state_dict())

        # Counters
        self.total_tac_updates = 0
        self.total_str_updates = 0
        self.total_adapt_calls = 0
        self.total_adapt_rollbacks = 0

    # =====================================================================
    # Acting
    # =====================================================================
    @torch.no_grad()
    def strategic_directive(self, obs: np.ndarray, noisy: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        d = self.strategic_actor(obs_t).cpu().numpy().squeeze(0)
        if noisy:
            d = d + np.random.normal(0.0, self.exploration_noise, size=d.shape)
        return np.clip(d, -1.0, 1.0)

    @torch.no_grad()
    def tactical_action(self, obs: np.ndarray, directive: np.ndarray,
                        noisy: bool = True) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dir_t = torch.as_tensor(directive, dtype=torch.float32, device=self.device).unsqueeze(0)
        a = self.tactical_actor(obs_t, dir_t).cpu().numpy().squeeze(0)
        if noisy:
            a = a + np.random.normal(0.0, self.exploration_noise, size=a.shape)
        return np.clip(a, -1.0, 1.0)

    # =====================================================================
    # Learning
    # =====================================================================
    def update_tactical(self, batch) -> Dict[str, float]:
        obs, directive, action, reward, next_obs, next_directive, done = batch

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise
                     ).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.tactical_actor_target(next_obs, next_directive) + noise
                           ).clamp(-1.0, 1.0)
            q1_t, q2_t = self.tactical_critic_target(next_obs, next_directive, next_action)
            q_target = reward + (1.0 - done) * self.gamma * torch.min(q1_t, q2_t)

        q1, q2 = self.tactical_critic(obs, directive, action)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        self.tac_critic_opt.zero_grad()
        critic_loss.backward()
        self.tac_critic_opt.step()

        info = {"tac_critic_loss": float(critic_loss.item())}
        self.total_tac_updates += 1

        if self.total_tac_updates % self.policy_delay == 0:
            actor_loss = -self.tactical_critic.q1_only(
                obs, directive, self.tactical_actor(obs, directive)
            ).mean()
            self.tac_actor_opt.zero_grad()
            actor_loss.backward()
            self.tac_actor_opt.step()
            info["tac_actor_loss"] = float(actor_loss.item())
            self._soft_update(self.tactical_actor,  self.tactical_actor_target)
            self._soft_update(self.tactical_critic, self.tactical_critic_target)
        return info

    def update_strategic(self, batch) -> Dict[str, float]:
        obs, directive, _, reward, next_obs, _, done = batch
        # For strategic MDP, the "action" is the directive itself
        with torch.no_grad():
            noise = (torch.randn_like(directive) * self.policy_noise
                     ).clamp(-self.noise_clip, self.noise_clip)
            next_dir = (self.strategic_actor_target(next_obs) + noise).clamp(-1.0, 1.0)
            q1_t, q2_t = self.strategic_critic_target(next_obs, next_dir)
            q_target = reward + (1.0 - done) * self.gamma * torch.min(q1_t, q2_t)

        q1, q2 = self.strategic_critic(obs, directive)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)
        self.str_critic_opt.zero_grad()
        critic_loss.backward()
        self.str_critic_opt.step()

        info = {"str_critic_loss": float(critic_loss.item())}
        self.total_str_updates += 1

        if self.total_str_updates % self.policy_delay == 0:
            actor_loss = -self.strategic_critic.q1_only(
                obs, self.strategic_actor(obs)
            ).mean()
            self.str_actor_opt.zero_grad()
            actor_loss.backward()
            self.str_actor_opt.step()
            info["str_actor_loss"] = float(actor_loss.item())
            self._soft_update(self.strategic_actor,  self.strategic_actor_target)
            self._soft_update(self.strategic_critic, self.strategic_critic_target)
        return info

    def _soft_update(self, src: nn.Module, tgt: nn.Module):
        with torch.no_grad():
            for p, p_t in zip(src.parameters(), tgt.parameters()):
                p_t.data.mul_(1 - self.tau)
                p_t.data.add_(self.tau * p.data)

    # =====================================================================
    # Online adaptive mechanism  (Section III-C)
    # =====================================================================
    def record_tracking(self, obs, directive, action, next_obs, tracking_error: float):
        """Called at every tactical step during deployment/evaluation."""
        if not self.adapt_enabled:
            return
        self.adapt_window.add(obs, directive, action, next_obs, tracking_error)

    def should_adapt(self) -> bool:
        if not self.adapt_enabled:
            return False
        if self._adapt_cooldown_ctr > 0:
            self._adapt_cooldown_ctr -= 1
            return False
        if self.adapt_window.size < 32:
            return False
        return self.adapt_window.mean_err() > self.adapt_threshold

    def _trainable_adapt_params(self) -> List[nn.Parameter]:
        """Return only the parameters of the last N linear layers for adaptation."""
        linears = [m for m in self.tactical_actor.net if isinstance(m, nn.Linear)]
        # Freeze bottom `adapt_frozen_layers` layers; adapt the rest.
        adapt_layers = linears[self.adapt_frozen_layers:]
        params = []
        for m in adapt_layers:
            params.extend(list(m.parameters()))
        return params

    def _snapshot_tactical(self) -> dict:
        return {k: v.detach().cpu().clone() for k, v in self.tactical_actor.state_dict().items()}

    def _restore_tactical(self, snapshot: dict):
        self.tactical_actor.load_state_dict(
            {k: v.to(self.device) for k, v in snapshot.items()}
        )

    def _param_deviation_from_base(self) -> float:
        """L2 deviation of current tactical actor from base (pre-adaptation) weights."""
        dev2 = 0.0
        cur = self.tactical_actor.state_dict()
        for k, v in cur.items():
            base = self._base_tactical_state[k].to(v.device)
            dev2 += ((v - base) ** 2).sum().item()
        return float(np.sqrt(dev2))

    def adapt_step(self, validation_batch=None) -> Dict[str, float]:
        """
        Perform one gradient step on the top layers of the tactical actor using
        the rolling window.  Truncated backprop — frozen lower layers are
        treated as fixed features (Eq. in Section III-C).

        After the step, optionally validate on `validation_batch`; if the
        pre-update critic estimate got worse, roll back.

        Returns dict of diagnostics.
        """
        if not self.should_adapt():
            return {"adapted": 0.0}

        self.total_adapt_calls += 1
        snapshot = self._snapshot_tactical()

        # Build loss: regress current actor toward an ideal action inferred from
        # tracking errors.  We use a simple surrogate — maximize critic Q value
        # of the current actor's action on the windowed states (acts like a
        # lightweight, data-conditioned policy-gradient step).
        obs_w, dir_w, _act_w, _next_w = self.adapt_window.to_tensors(self.device)

        params = self._trainable_adapt_params()
        if not params:
            return {"adapted": 0.0}

        optimizer = torch.optim.SGD(params, lr=self.adapt_lr)
        optimizer.zero_grad()
        a = self.tactical_actor(obs_w, dir_w)
        q = self.tactical_critic.q1_only(obs_w, dir_w, a)
        loss = -q.mean()
        loss.backward()
        optimizer.step()

        # Trust-region projection: clip weight delta to stay within L2 ball
        dev = self._param_deviation_from_base()
        rolled_back = False
        if dev > self.adapt_trust_region:
            # Simple scaling rollback: linearly interpolate back towards base
            scale = self.adapt_trust_region / (dev + 1e-12)
            cur = self.tactical_actor.state_dict()
            with torch.no_grad():
                for k in cur:
                    base = self._base_tactical_state[k].to(cur[k].device)
                    cur[k].copy_(base + (cur[k] - base) * scale)

        # Validation (optional): if provided batch shows degraded critic value, rollback.
        if validation_batch is not None:
            vobs, vdir, vact, _, _, _, _ = validation_batch
            with torch.no_grad():
                q_before = self.tactical_critic.q1_only(vobs, vdir, vact).mean().item()
                q_after = self.tactical_critic.q1_only(
                    vobs, vdir, self.tactical_actor(vobs, vdir)
                ).mean().item()
                if q_after < q_before - 1e-3:
                    self._restore_tactical(snapshot)
                    self.total_adapt_rollbacks += 1
                    rolled_back = True

        self._adapt_cooldown_ctr = self.adapt_cooldown_steps
        return {
            "adapted": 1.0,
            "adapt_loss": float(loss.item()),
            "adapt_param_dev": dev,
            "adapt_rolled_back": float(rolled_back),
            "adapt_mean_err": self.adapt_window.mean_err(),
        }

    def commit_adaptation_as_base(self):
        """Snapshot the current tactical actor as the new baseline."""
        self._base_tactical_state = self._snapshot_tactical()

    # =====================================================================
    # Persistence
    # =====================================================================
    def save(self, path: str):
        torch.save({
            "tactical_actor":          self.tactical_actor.state_dict(),
            "tactical_actor_target":   self.tactical_actor_target.state_dict(),
            "tactical_critic":         self.tactical_critic.state_dict(),
            "tactical_critic_target":  self.tactical_critic_target.state_dict(),
            "strategic_actor":         self.strategic_actor.state_dict(),
            "strategic_actor_target":  self.strategic_actor_target.state_dict(),
            "strategic_critic":        self.strategic_critic.state_dict(),
            "strategic_critic_target": self.strategic_critic_target.state_dict(),
            "base_tactical_state":     self._base_tactical_state,
        }, path)

    def load(self, path: str, map_location: Optional[str] = None):
        ckpt = torch.load(path, map_location=map_location or self.device)
        self.tactical_actor.load_state_dict(ckpt["tactical_actor"])
        self.tactical_actor_target.load_state_dict(ckpt["tactical_actor_target"])
        self.tactical_critic.load_state_dict(ckpt["tactical_critic"])
        self.tactical_critic_target.load_state_dict(ckpt["tactical_critic_target"])
        self.strategic_actor.load_state_dict(ckpt["strategic_actor"])
        self.strategic_actor_target.load_state_dict(ckpt["strategic_actor_target"])
        self.strategic_critic.load_state_dict(ckpt["strategic_critic"])
        self.strategic_critic_target.load_state_dict(ckpt["strategic_critic_target"])
        self._base_tactical_state = ckpt.get("base_tactical_state",
                                             self._snapshot_tactical())
