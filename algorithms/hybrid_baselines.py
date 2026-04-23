"""
Hybrid baselines used in Table 4 of the paper:
    - GA-DDPG    : DDPG whose action is periodically refined by genetic search
    - PSO-MPC    : receding-horizon MPC with per-step Particle Swarm Optimization
    - NN-GA      : neural-network-assisted genetic optimization

These are *reference implementations* intended to represent the design
patterns discussed in the manuscript (not verbatim reproductions of any
one published system). Each controller exposes the same act/update API as
TD3Agent so it can be dropped into the same training/evaluation loop.
"""
from __future__ import annotations
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rocket_rl.networks import TacticalActor


# =======================================================================
# GA-DDPG  (actor-critic with genetic action refinement)
# =======================================================================
class GADDPGAgent:
    """
    DDPG-style deterministic actor trained with TD error.
    At *deployment* time, actions are locally refined by a small GA.
    """
    def __init__(self, obs_dim: int, action_dim: int, cfg, device: str = "cpu",
                 ga_pop: int = 16, ga_generations: int = 4, ga_sigma: float = 0.1):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.cfg = cfg
        self.device = device

        hidden = tuple(cfg.tactical_hidden)
        self.actor = TacticalActor(obs_dim, 0, action_dim, hidden=hidden).to(device)
        self.actor_target = type(self.actor)(obs_dim, 0, action_dim, hidden=hidden).to(device)
        self.actor_target.load_state_dict(self.actor.state_dict())
        for p in self.actor_target.parameters():
            p.requires_grad = False

        # Single critic (vanilla DDPG)
        in_dim = obs_dim + action_dim
        sizes = [in_dim, *hidden, 1]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.critic = nn.Sequential(*layers).to(device)
        self.critic_target = type(self.critic)(*layers).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.gamma = cfg.gamma
        self.tau = cfg.tau
        self.exploration_noise = cfg.exploration_noise
        self.ga_pop = ga_pop
        self.ga_generations = ga_generations
        self.ga_sigma = ga_sigma

    def _q(self, obs_t, action_t):
        return self.critic(torch.cat([obs_t, action_t], dim=-1))

    @torch.no_grad()
    def act(self, obs: np.ndarray, noisy: bool = True) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        dummy = torch.zeros((1, 0), device=self.device)
        base = self.actor(obs_t, dummy)

        if noisy:
            # During exploration we rely on Gaussian noise, not GA (too slow)
            a = base.cpu().numpy().squeeze(0)
            a = a + np.random.normal(0.0, self.exploration_noise, size=a.shape)
            return np.clip(a, -1.0, 1.0)

        # Deployment: GA refinement around the actor's prediction
        pop = base.repeat(self.ga_pop, 1)
        pop = pop + torch.randn_like(pop) * self.ga_sigma
        pop = pop.clamp(-1.0, 1.0)
        obs_rep = obs_t.repeat(self.ga_pop, 1)
        for _ in range(self.ga_generations):
            q_vals = self._q(obs_rep, pop).squeeze(-1)
            top_k = torch.topk(q_vals, k=max(2, self.ga_pop // 4)).indices
            elites = pop[top_k]
            # Crossover + mutation
            children = []
            while len(children) < self.ga_pop - len(elites):
                p1 = elites[np.random.randint(len(elites))]
                p2 = elites[np.random.randint(len(elites))]
                mask = torch.rand_like(p1) > 0.5
                child = torch.where(mask, p1, p2)
                child = child + torch.randn_like(child) * self.ga_sigma * 0.5
                children.append(child.clamp(-1.0, 1.0))
            pop = torch.stack(list(elites) + children, dim=0)
        q_vals = self._q(obs_rep, pop).squeeze(-1)
        best = pop[q_vals.argmax()].cpu().numpy()
        return np.clip(best, -1.0, 1.0)

    def update(self, batch):
        obs, directive, action, reward, next_obs, next_directive, done = batch
        with torch.no_grad():
            dummy_nd = torch.zeros((next_obs.shape[0], 0), device=self.device)
            na = self.actor_target(next_obs, dummy_nd)
            q_t = self.critic_target(torch.cat([next_obs, na], dim=-1))
            target = reward + (1.0 - done) * self.gamma * q_t

        q = self._q(obs, action)
        critic_loss = F.mse_loss(q, target)
        self.critic_opt.zero_grad(); critic_loss.backward(); self.critic_opt.step()

        dummy = torch.zeros((obs.shape[0], 0), device=self.device)
        actor_loss = -self._q(obs, self.actor(obs, dummy)).mean()
        self.actor_opt.zero_grad(); actor_loss.backward(); self.actor_opt.step()

        # Soft update
        with torch.no_grad():
            for p, p_t in zip(self.actor.parameters(), self.actor_target.parameters()):
                p_t.data.mul_(1 - self.tau); p_t.data.add_(self.tau * p.data)
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.data.mul_(1 - self.tau); p_t.data.add_(self.tau * p.data)

        return {"critic_loss": float(critic_loss.item()),
                "actor_loss": float(actor_loss.item())}


# =======================================================================
# PSO-MPC  (receding-horizon MPC with per-step PSO)
# =======================================================================
class PSOMPCController:
    """
    Zero-order receding-horizon controller. At each decision step, it runs a
    short Particle Swarm Optimization over a candidate control sequence of
    length `horizon`; the first action of the best sequence is applied.

    Requires an internal *simulator* callable mimicking the env dynamics;
    the user-provided `dynamics_fn(state, actions) -> final_cost` does the
    rollout cost evaluation in a vectorized manner.
    """
    def __init__(self, action_dim: int, dynamics_fn: Callable,
                 horizon: int = 20, swarm_size: int = 32,
                 iterations: int = 15,
                 w_inertia: float = 0.5, c1: float = 1.5, c2: float = 1.5,
                 seed: Optional[int] = None):
        self.action_dim = action_dim
        self.dynamics_fn = dynamics_fn
        self.horizon = horizon
        self.swarm_size = swarm_size
        self.iterations = iterations
        self.w = w_inertia
        self.c1 = c1
        self.c2 = c2
        self.rng = np.random.default_rng(seed)

    def plan(self, state: np.ndarray) -> np.ndarray:
        H, A, S = self.horizon, self.action_dim, self.swarm_size
        # Particles live in [-1, 1]^{H*A}
        pos = self.rng.uniform(-1.0, 1.0, size=(S, H, A))
        vel = self.rng.uniform(-0.1, 0.1, size=(S, H, A))
        pbest_pos = pos.copy()
        pbest_cost = np.full(S, np.inf)
        gbest_pos = pos[0].copy()
        gbest_cost = np.inf
        for _ in range(self.iterations):
            costs = np.array([self.dynamics_fn(state, pos[i]) for i in range(S)])
            better = costs < pbest_cost
            pbest_pos[better] = pos[better]
            pbest_cost[better] = costs[better]
            if costs.min() < gbest_cost:
                gbest_cost = costs.min()
                gbest_pos = pos[costs.argmin()].copy()
            r1 = self.rng.random(size=(S, H, A))
            r2 = self.rng.random(size=(S, H, A))
            vel = (self.w * vel
                   + self.c1 * r1 * (pbest_pos - pos)
                   + self.c2 * r2 * (gbest_pos[None, ...] - pos))
            pos = np.clip(pos + vel, -1.0, 1.0)
        return gbest_pos[0]

    def act(self, obs_or_state: np.ndarray) -> np.ndarray:
        """Compatibility wrapper: expects the *full simulation state* in MPC mode."""
        return self.plan(obs_or_state)


# =======================================================================
# NN-GA  (neural-network-assisted GA)
# =======================================================================
class NNGAController:
    """
    An offline-trained surrogate neural net scores candidate action sequences
    that are evolved by a GA. This is an approximate reproduction of the
    pattern in Refs. [19, 20] of the paper.
    """
    def __init__(self, obs_dim: int, action_dim: int, horizon: int = 10,
                 pop: int = 32, generations: int = 20,
                 surrogate_hidden: Tuple[int, ...] = (128, 128),
                 device: str = "cpu"):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.pop = pop
        self.generations = generations
        self.device = device

        # Surrogate: (obs, action_sequence_flat) -> predicted terminal cost
        in_dim = obs_dim + horizon * action_dim
        layers = []
        sizes = [in_dim, *surrogate_hidden, 1]
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.surrogate = nn.Sequential(*layers).to(device)
        self.surrogate_opt = torch.optim.Adam(self.surrogate.parameters(), lr=3e-4)

    def train_surrogate(self, dataset):
        """dataset = list of (obs, action_seq_flat, true_cost)"""
        if not dataset:
            return
        obs = torch.as_tensor(np.stack([d[0] for d in dataset]), dtype=torch.float32,
                              device=self.device)
        act = torch.as_tensor(np.stack([d[1] for d in dataset]), dtype=torch.float32,
                              device=self.device)
        cost = torch.as_tensor(np.array([d[2] for d in dataset]), dtype=torch.float32,
                               device=self.device).unsqueeze(-1)
        x = torch.cat([obs, act], dim=-1)
        pred = self.surrogate(x)
        loss = F.mse_loss(pred, cost)
        self.surrogate_opt.zero_grad(); loss.backward(); self.surrogate_opt.step()
        return float(loss.item())

    @torch.no_grad()
    def _score(self, obs: np.ndarray, sequences: np.ndarray) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        seqs = torch.as_tensor(sequences.reshape(sequences.shape[0], -1),
                               dtype=torch.float32, device=self.device)
        obs_rep = obs_t.unsqueeze(0).repeat(seqs.shape[0], 1)
        return self.surrogate(torch.cat([obs_rep, seqs], dim=-1)).squeeze(-1).cpu().numpy()

    def act(self, obs: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        P = self.pop
        pop = rng.uniform(-1.0, 1.0, size=(P, self.horizon, self.action_dim))
        for _ in range(self.generations):
            scores = self._score(obs, pop)
            order = np.argsort(scores)
            elites = pop[order[: max(2, P // 4)]]
            children = []
            while len(children) < P - len(elites):
                p1 = elites[rng.integers(len(elites))]
                p2 = elites[rng.integers(len(elites))]
                mask = rng.random(size=p1.shape) > 0.5
                child = np.where(mask, p1, p2)
                child = child + rng.normal(0.0, 0.1, size=child.shape)
                children.append(np.clip(child, -1.0, 1.0))
            pop = np.concatenate([elites, np.stack(children, axis=0)], axis=0)
        best = pop[0]
        return best[0]
