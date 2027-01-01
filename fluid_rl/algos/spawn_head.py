"""SECA-2: team-level spawn controller with centralized team critic.

Motivation (see artifacts/02-interior-optimum-and-seca2.md)
----------------------------------------------------------
On the 12-prey / cap-6 economy the flat VDN policy over-spawns to the cap.
A paired 128-layout budget sweep shows the true team return is maximised at
B* = 3 spawns (5 agents, +10.03) while B = 4 (cap, +5.57) is worse: the 4th
spawn has negative marginal team value (-4.46). Flat VDN cannot express this
because its spawn decision is an action inside the shared per-agent Q trunk,
whose additive decomposition over agents does not represent population-level
diminishing returns (and SECA-1 showed that regressing a spawn target into
that shared trunk destabilises the TD loss).

SECA-2 therefore gives the spawn decision its own policy head and its own
optimizer, and scores it with a *team-level counterfactual advantage* from a
centralised critic that observes the whole team and the population size:

    V_phi(s_team),  s_team = masked-mean of active observations ++ n / M
    A(s, g) = r_team + gamma * (1 - done) * V_phi'(s'_team) - V_phi(s_team)

The actor loss routes this team advantage to every spawn decision taken at
that step:

    L_actor = -E[ sum_m mask_m log pi_theta(g_m | o_m, n/M) * A(s, g) ]
              - beta * E[ sum_m mask_m H(pi_theta(. | o_m, n/M)) ]

The critic is trained by TD(0) on team returns only, so its value is a
function of population size and state; the spawn head then increases the
probability of spawning only when the team-level value of the next
population level exceeds its cost (and decreases it when marginal value is
negative, as for the 4th spawn).  Movement actions stay with VDN, with the
SPAWN action masked out of its argmax, so the two objectives share neither
a trunk nor an optimizer (avoiding the SECA-1 failure mode).
"""

from __future__ import annotations

import copy
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AlgoConfig


def _mlp(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


def pool_team(obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked mean over active slots. obs (..., M, D), mask (..., M)."""
    m = mask.unsqueeze(-1)
    denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return (obs * m).sum(dim=-2) / denom


def pop_fraction(mask: torch.Tensor) -> torch.Tensor:
    """Active fraction n / M from a (..., M) mask."""
    return mask.sum(dim=-1) / float(mask.shape[-1])


def shaped_team_reward(
    r_team: torch.Tensor,
    mask_t: torch.Tensor,
    next_mask_t: torch.Tensor,
    done_t: torch.Tensor,
    potential,
    gamma: float,
) -> torch.Tensor:
    """Potential-based team shaping r' = r + gamma*(1-done)*Phi(n') - Phi(n).

    ``potential`` (list indexable by agent count n) is a population potential
    amortising the block value of expansion.  Because it is potential-based on
    all non-terminal transitions and the next-state term is zeroed at
    termination (Phi(terminal) = 0), the episode objective is unchanged up to
    the constant -Phi(n_0): the optimal policy is preserved.
    """
    if not potential:
        return r_team
    phi = torch.as_tensor(potential, dtype=r_team.dtype, device=r_team.device)
    hi = len(potential) - 1
    n_t = mask_t.sum(dim=-1).long().clamp(0, hi)
    n_next = next_mask_t.sum(dim=-1).long().clamp(0, hi)
    return (r_team
            + gamma * (1.0 - done_t) * phi[n_next]
            - phi[n_t])


def shaped_agent_rewards(
    rewards: torch.Tensor,
    mask_t: torch.Tensor,
    next_mask_t: torch.Tensor,
    done_t: torch.Tensor,
    potential,
    gamma: float,
) -> torch.Tensor:
    """Per-agent reward shaping whose active-mask sum is shaped_team_reward.

    Used by the fair-shaping control (flat VDN trained with the same oracle
    population potential as SECA-2, but no separate spawn head / team critic).
    The team shaping delta is split evenly over active agents so that
    ``(r_shaped * mask).sum(-1)`` equals ``shaped_team_reward(r_team, ...)``;
    optional fields for inactive slots remain zero.
    """
    if not potential:
        return rewards
    r_team = (rewards * mask_t).sum(dim=-1)
    r_team_shaped = shaped_team_reward(
        r_team, mask_t, next_mask_t, done_t, potential, gamma)
    delta = r_team_shaped - r_team
    n_active = mask_t.sum(dim=-1).clamp(min=1.0)
    share = (delta / n_active).unsqueeze(-1) * mask_t
    return rewards + share


class TeamCritic(nn.Module):
    """Centralised team value V_phi(s_team) predicting remaining joint return.

    Input: masked-mean active observations (D) + population fraction (1).
    """

    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = _mlp(obs_dim + 1, hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([pool_team(obs, mask), pop_fraction(mask).unsqueeze(-1)],
                      dim=-1)
        return self.net(x).squeeze(-1)


class SpawnActor(nn.Module):
    """Per-active-agent binary spawn head pi_theta(spawn_i | o_i, n / M).

    Takes no SPAWN-vs-movement Q input: it is a dedicated when-to-spawn
    controller, owned by a separate optimizer from the VDN movement Q.
    """

    def __init__(self, obs_dim: int, hidden: int = 64,
                 init_bias: float = -1.0):
        super().__init__()
        self.net = _mlp(obs_dim + 1, hidden, 1)
        # Start conservative (p ~ 0.27) so early collection is not dominated
        # by cap-saturating spawn bursts.
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pf = pop_fraction(mask).unsqueeze(-1).unsqueeze(-1)
        pf = pf.expand(*obs.shape[:-1], 1)
        return self.net(torch.cat([obs, pf], dim=-1)).squeeze(-1)


class SpawnController:
    """Online A2C controller for the spawn head with a team critic.

    One gradient step per vectorised environment step (on-policy): the actor
    and critic optimizers are completely separate from VDN's Adam optimizer.
    """

    def __init__(self, obs_dim: int, cfg: AlgoConfig, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.obs_dim = int(obs_dim)
        self.actor = SpawnActor(
            obs_dim, cfg.spawn_head_hidden, cfg.spawn_init_bias).to(device)
        self.critic = TeamCritic(obs_dim, cfg.spawn_head_hidden).to(device)
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor_optim = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.spawn_head_lr)
        self.critic_optim = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.spawn_head_lr)
        self.update_count = 0
        self._cache: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------ #
    def _tensors(self, obs: np.ndarray, mask: np.ndarray):
        obs_t = torch.as_tensor(
            np.array(obs, dtype=np.float32, copy=True), device=self.device)
        mask_t = torch.as_tensor(
            np.array(mask, dtype=np.float32, copy=True), device=self.device)
        return obs_t, mask_t

    @torch.no_grad()
    def spawn_probs(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Current P(spawn) per slot (numpy, inactive slots zero)."""
        obs_t, mask_t = self._tensors(obs, mask)
        p = torch.sigmoid(self.actor(obs_t, mask_t)) * mask_t
        return p.cpu().numpy().astype(np.float32)

    def act(self, obs: np.ndarray, mask: np.ndarray,
            evaluate: bool = False, spawn_explore: float = 0.0) -> np.ndarray:
        """Choose binary spawn decisions g (B, M) int64; 0 on inactive slots.

        Training mode samples from a mixture behaviour policy
        ``(1 - eta) * pi_theta + eta * Uniform{0, 1}`` per active slot, where
        ``eta = spawn_explore`` is the exploration floor that keeps spawn
        events flowing while the actor/critic are still learning (without it
        the initial -10 spawn cost drives p -> 0 and the head never samples a
        spawn again).  The exact mixture log-prob is used for the actor
        gradient.  Evaluation mode is deterministic: spawn iff p >= 0.5.
        """
        obs_t, mask_t = self._tensors(obs, mask)
        if evaluate:
            with torch.no_grad():
                probs = torch.sigmoid(self.actor(obs_t, mask_t))
                g = (probs >= 0.5).float() * mask_t
            self._cache = None
            return g.cpu().numpy().astype(np.int64)

        logits = self.actor(obs_t, mask_t)
        dist = torch.distributions.Bernoulli(logits=logits)
        g_pi = dist.sample()
        eta = float(spawn_explore)
        if eta > 0.0:
            use_rand = torch.rand_like(mask_t) < eta
            g_rand = torch.bernoulli(torch.full_like(mask_t, 0.5))
            g = torch.where(use_rand, g_rand, g_pi)
        else:
            g = g_pi
        # Inactive slots are masked out of both the loss and the env action.
        g = g * mask_t

        p1 = dist.probs.clamp(1e-6, 1.0 - 1e-6)
        p_pi_taken = torch.where(g > 0.5, p1, 1.0 - p1)
        p_mix_taken = eta * 0.5 + (1.0 - eta) * p_pi_taken
        logp = (torch.log(p_mix_taken) * mask_t).sum(dim=-1)
        entropy = (dist.entropy() * mask_t).sum(dim=-1)
        value = self.critic(obs_t, mask_t)
        p_mean = (p1 * mask_t).sum() / mask_t.sum().clamp(min=1.0)
        spawn_rate = (g * mask_t).sum() / mask_t.sum().clamp(min=1.0)
        self._cache = {
            "mask": mask_t,
            "g": g,
            "sum_logp": logp,
            "sum_entropy": entropy,
            "value": value,
            "p_mean": float(p_mean.item()),
            "spawn_rate": float(spawn_rate.item()),
            "explore": eta,
        }
        return g.cpu().numpy().astype(np.int64)

    # ------------------------------------------------------------------ #
    def update(self, rewards: np.ndarray, next_obs: np.ndarray,
               next_mask: np.ndarray, done: np.ndarray,
               train_actor: bool = True) -> Dict[str, float]:
        """One on-policy actor + critic step using the cached pre-step state.

        ``train_actor=False`` (critic warm-up) still trains the critic and
        reports metrics but leaves the spawn actor untouched.
        """
        cache = self._cache
        self._cache = None
        if cache is None:
            return {}

        cfg = self.cfg
        mask_t = cache["mask"]
        rew = torch.as_tensor(
            np.array(rewards, dtype=np.float32, copy=True), device=self.device)
        r_team = (rew * mask_t).sum(dim=-1)                    # (B,)
        done_t = torch.as_tensor(
            np.array(done, dtype=np.float32, copy=True), device=self.device)
        nobs_t, nmask_t = self._tensors(next_obs, next_mask)

        r_team_shaped = shaped_team_reward(
            r_team, mask_t, nmask_t, done_t,
            getattr(cfg, "spawn_potential", None), cfg.gamma)

        with torch.no_grad():
            v_next = self.target_critic(nobs_t, nmask_t)
            td_target = r_team_shaped + cfg.gamma * (1.0 - done_t) * v_next

        advantage = (td_target - cache["value"]).detach()
        actor_loss = (
            -(cache["sum_logp"] * advantage).mean()
            - cfg.spawn_entropy * cache["sum_entropy"].mean()
        )
        critic_loss = F.mse_loss(cache["value"], td_target)

        if train_actor:
            self.actor_optim.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), cfg.grad_clip)
            self.actor_optim.step()

        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.critic_optim.step()

        self.update_count += 1
        if self.update_count % cfg.target_update_interval == 0:
            self.target_critic.load_state_dict(self.critic.state_dict())

        has_spawn = (cache["g"] * mask_t).sum(dim=-1) > 0
        adv_spawn = (float(advantage[has_spawn].mean().item())
                     if bool(has_spawn.any()) else float("nan"))
        return {
            "spawn_head/p_spawn": float(cache["p_mean"]),
            "spawn_head/spawn_rate": float(cache["spawn_rate"]),
            "spawn_head/explore": float(cache["explore"]),
            "spawn_head/adv": float(advantage.mean().item()),
            "spawn_head/adv_spawn": adv_spawn,
            "spawn_head/abs_adv": float(advantage.abs().mean().item()),
            "spawn_head/entropy": float(cache["sum_entropy"].mean().item()),
            "spawn_head/value": float(cache["value"].mean().item()),
            "spawn_head/actor_loss": float(actor_loss.item()),
            "spawn_head/critic_loss": float(critic_loss.item()),
            "spawn_head/target": float(td_target.mean().item()),
            "spawn_head/reward_shaped": float(r_team_shaped.mean().item()),
        }

    # ------------------------------------------------------------------ #
    def state_dict(self) -> Dict[str, object]:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "update_count": self.update_count,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target_critic.load_state_dict(state["target_critic"])
        if "actor_optim" in state:
            self.actor_optim.load_state_dict(state["actor_optim"])
        if "critic_optim" in state:
            self.critic_optim.load_state_dict(state["critic_optim"])
        self.update_count = int(state.get("update_count", 0))
