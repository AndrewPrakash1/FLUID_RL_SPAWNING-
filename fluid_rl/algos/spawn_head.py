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


# =========================================================================== #
# Typed hierarchical spawn head for Fluid LBF (learned block team advantage)
# =========================================================================== #
class TypedSpawnActor(nn.Module):
    """Centralized high-level spawn/type head pi_theta(a | s_team, s_slots).

    Categories: a = 0 (no spawn this step) or a = k+1 (spawn from active slot
    k).  Under Fluid LBF's inherited-level rule the chosen parent slot's level
    determines the child type (level 1 or 2), so the categorical action jointly
    selects *when* to spawn and *what type / which parent* spawns.  The
    policy gradient for a spawn decision therefore lands directly on the
    initiating parent's slot action (lineage credit to the parent).

    Each slot logit sees the slot's own observation plus that slot's level
    feature and the team context (masked-mean observation + population
    fraction); the no-spawn logit sees the team context.
    """

    def __init__(self, obs_dim: int, max_agents: int, hidden: int = 64,
                 init_bias: float = -3.0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.max_agents = int(max_agents)
        team_dim = self.obs_dim + 1
        slot_in = team_dim + self.obs_dim + 1  # team + slot obs + slot level
        self.slot_mlp = _mlp(slot_in, hidden, 1)
        self.no_spawn_mlp = _mlp(team_dim, hidden, 1)
        # Start conservative: negative bias on spawn-from-slot logits so
        # early collection is not dominated by immediate spawn spam.
        nn.init.constant_(self.slot_mlp[-1].bias, float(init_bias))
        nn.init.constant_(self.no_spawn_mlp[-1].bias, 0.0)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor,
                levels: torch.Tensor) -> torch.Tensor:
        """Return categorical logits (B, M+1): [no-spawn, slot 0, ..., slot M-1]."""
        team = torch.cat([pool_team(obs, mask), pop_fraction(mask).unsqueeze(-1)],
                         dim=-1)                                   # (B, D+1)
        team_exp = team.unsqueeze(1).expand(-1, self.max_agents, -1)
        slot_in = torch.cat([team_exp, obs, levels.unsqueeze(-1)], dim=-1)
        slot_logits = self.slot_mlp(slot_in).squeeze(-1)            # (B, M)
        no_logit = self.no_spawn_mlp(team).squeeze(-1)              # (B,)
        logits = torch.cat([no_logit.unsqueeze(-1), slot_logits], dim=-1)
        # Inactive slots can never be selected as parent.
        inactive = mask < 0.5
        logits = logits.clone()
        logits[:, 1:] = logits[:, 1:].masked_fill(inactive, -1e9)
        return logits


class TypedTeamCritic(nn.Module):
    """Centralized team critic V_phi(s) for the block/option advantage.

    Input: masked-mean active observation + population fraction + mean active
    level (team composition). Trained on true team return; no oracle potential.
    """

    def __init__(self, obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = _mlp(obs_dim + 2, hidden, 1)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor,
                levels: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1)
        denom = mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        pooled = (obs * m).sum(dim=-2) / denom
        mean_level = (levels * mask).sum(dim=-1, keepdim=True) / denom
        x = torch.cat([pooled, pop_fraction(mask).unsqueeze(-1), mean_level],
                      dim=-1)
        return self.net(x).squeeze(-1)


class TypedSpawnController:
    """Online block-A2C controller for a typed hierarchical spawn head.

    The spawn/type head acts as a high-level option over the low-level VDN
    movement policy.  It is trained on-policy with a learned GAE(lambda)
    block team advantage from ``TypedTeamCritic`` on the true team reward
    (no oracle population potential): ``A_t = sum_l (gamma*lambda)^l delta_{t+l}``
    over a block of ``cfg.spawn_block_steps`` env steps, where
    ``delta_t = r_team,t + gamma (1-done_t) V(s_{t+1}) - V(s_t)``.
    The advantage of the chosen categorical action (parent slot k, or
    no-spawn) is attributed to that decision, i.e. a spawn child's credit goes
    to the parent slot that initiated it.
    """

    def __init__(self, obs_dim: int, max_agents: int, cfg: AlgoConfig,
                 device: str = "cpu", slot_level_indices=None,
                 spawn_action: int = 6):
        self.cfg = cfg
        self.device = device
        self.obs_dim = int(obs_dim)
        self.max_agents = int(max_agents)
        self.spawn_action = int(spawn_action)
        if slot_level_indices is None:
            # LBF observation layout: 3*num_food + 6*max_agents + 2,
            # level field is the 3rd scalar of each agent's 6-scalar block.
            num_food = (self.obs_dim - 6 * self.max_agents - 2) // 3
            if (3 * num_food + 6 * self.max_agents + 2) != self.obs_dim:
                raise ValueError(
                    "slot_level_indices is required for non-LBF obs layouts")
            slot_level_indices = [3 * num_food + 6 * i + 2
                                  for i in range(self.max_agents)]
        self._slot_idx = torch.arange(
            self.max_agents, device=device, dtype=torch.long)
        self._level_idx = torch.as_tensor(
            list(slot_level_indices), device=device, dtype=torch.long)

        self.actor = TypedSpawnActor(
            obs_dim, max_agents, cfg.spawn_head_hidden,
            cfg.spawn_init_bias).to(device)
        self.critic = TypedTeamCritic(obs_dim, cfg.spawn_head_hidden).to(device)
        self.target_critic = copy.deepcopy(self.critic)
        for p in self.target_critic.parameters():
            p.requires_grad_(False)
        self.actor_optim = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.spawn_head_lr)
        self.critic_optim = torch.optim.Adam(
            self.critic.parameters(), lr=cfg.spawn_head_lr)
        self.update_count = 0
        self.critic_update_count = 0
        self._pending: Optional[Dict[str, object]] = None
        self._buf: list = []

    # ------------------------------------------------------------------ #
    def _tensors(self, obs: np.ndarray, mask: np.ndarray):
        obs_t = torch.as_tensor(
            np.array(obs, dtype=np.float32, copy=True), device=self.device)
        mask_t = torch.as_tensor(
            np.array(mask, dtype=np.float32, copy=True), device=self.device)
        return obs_t, mask_t

    def _levels(self, obs_t: torch.Tensor) -> torch.Tensor:
        """Per-slot raw agent level feature (B, M) from the obs vector."""
        return obs_t[:, self._slot_idx, self._level_idx]

    def _allowed(self, mask_t: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.ones_like(mask_t[:, :1]), mask_t], dim=1)

    def _mixture_probs(self, logits: torch.Tensor, mask_t: torch.Tensor,
                       eta: float) -> torch.Tensor:
        p_pi = torch.softmax(logits, dim=-1)
        if eta <= 0.0:
            return p_pi
        allowed = self._allowed(mask_t)
        u = allowed / allowed.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (1.0 - eta) * p_pi + eta * u

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def act(self, obs: np.ndarray, mask: np.ndarray,
            evaluate: bool = False, spawn_explore: float = 0.0) -> np.ndarray:
        """Choose spawn decisions g (B, M) in {0,1}; at most one 1 per row.

        Deterministic evaluation picks argmax over [no-spawn, active slots].
        Training samples from the mixture behaviour policy
        ``(1-eta)*pi_theta + eta*Uniform{no-spawn, active slots}``.
        """
        obs_t, mask_t = self._tensors(obs, mask)
        levels_t = self._levels(obs_t)
        logits = self.actor(obs_t, mask_t, levels_t)
        b = obs_t.shape[0]
        if evaluate:
            a = logits.argmax(dim=-1)                          # (B,)
            self._pending = None
        else:
            eta = float(spawn_explore)
            p_mix = self._mixture_probs(logits, mask_t, eta)
            a = torch.multinomial(p_mix, 1).squeeze(-1)
            self._pending = {
                "obs": obs_t.detach().cpu(),
                "mask": mask_t.detach().cpu(),
                "a": a.detach().cpu(),
                "eta": eta,
            }
        g = torch.zeros((b, self.max_agents), dtype=torch.int64)
        a_cpu = a.detach().cpu()
        spawn_rows = a_cpu > 0
        if bool(spawn_rows.any()):
            g[spawn_rows, a_cpu[spawn_rows] - 1] = 1
        return g.numpy().astype(np.int64)

    # ------------------------------------------------------------------ #
    def observe(self, rewards: np.ndarray, next_obs: np.ndarray,
                next_mask: np.ndarray, done: np.ndarray, info: Optional[Dict],
                train_actor: bool = True) -> Dict[str, float]:
        """Record one on-policy step; train the critic every step.

        The critic is updated with a 1-step TD(0) regression on the true team
        reward at every vectorised environment step (using a target critic for
        the bootstrap), so it gets one gradient step per vector step instead
        of one per block.  That keeps V(s_team) reasonably accurate while the
        actor is frozen in warm-up.  The actor is updated only when a block of
        ``spawn_block_steps`` steps is complete, with GAE(lambda) computed from
        the critic values stored alongside each step.
        """
        if self._pending is None:
            return {}
        pending = self._pending
        self._pending = None
        cfg = self.cfg
        mask_cpu = pending["mask"]                          # (B,M) cpu
        r_team = torch.as_tensor(
            np.array(rewards, dtype=np.float32, copy=True),
            device=self.device)
        r_team = (r_team * mask_cpu.to(self.device)).sum(dim=-1)
        done_t = torch.as_tensor(
            np.array(done, dtype=np.float32, copy=True), device=self.device)
        nobs = torch.as_tensor(
            np.array(next_obs, dtype=np.float32, copy=True), device=self.device)
        nmask = torch.as_tensor(
            np.array(next_mask, dtype=np.float32, copy=True), device=self.device)
        obs_t = pending["obs"].to(self.device)
        mask_t = mask_cpu.to(self.device)
        lv_t = self._levels(obs_t)
        nlv_t = self._levels(nobs)

        # ---- per-step critic update (TD(0) on true team reward) ----------
        v = self.critic(obs_t, mask_t, lv_t)
        with torch.no_grad():
            v_next = self.target_critic(nobs, nmask, nlv_t)
            td_target = r_team + cfg.gamma * (1.0 - done_t) * v_next
        critic_loss = F.mse_loss(v, td_target.detach())
        self.critic_optim.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip)
        self.critic_optim.step()
        self.critic_update_count += 1
        if self.critic_update_count % max(1, int(cfg.target_update_interval)) == 0:
            self.target_critic.load_state_dict(self.critic.state_dict())

        a = pending["a"]                                    # (B,)
        # Realized lineage: child created (and its type) if a spawn request
        # succeeded this step.
        realized = torch.zeros(a.shape[0], dtype=torch.bool)
        realized_type2 = torch.zeros(a.shape[0], dtype=torch.bool)
        if info is not None and "new_agent_mask" in info:
            new_mask = np.asarray(info["new_agent_mask"], dtype=np.float32)
            has_new = new_mask.sum(axis=1) > 0.5
            realized = torch.as_tensor(has_new)
            if "child_type" in info:
                ctype = np.asarray(info["child_type"], dtype=np.float32)
                # At most one child per row in the categorical-head runs.
                t2 = ((new_mask > 0.5) & (ctype >= 1.5)).any(axis=1)
                realized_type2 = torch.as_tensor(t2)
        self._buf.append({
            "obs": pending["obs"], "mask": pending["mask"],
            "a": a, "eta": pending["eta"], "reward": r_team.detach().cpu(),
            "done": done_t.detach().cpu(), "v_s": v.detach().cpu(),
            "v_next": v_next.detach().cpu(),
            "realized": realized, "realized_type2": realized_type2,
        })
        step_metrics = {
            "spawn_head/critic_loss": float(critic_loss.item()),
            "spawn_head/value": float(v.detach().mean().item()),
        }
        if len(self._buf) < max(1, int(cfg.spawn_block_steps)):
            return step_metrics
        out = self._update(train_actor=train_actor)
        self._buf = []
        out.update(step_metrics)
        return out

    # ------------------------------------------------------------------ #
    def _update(self, train_actor: bool = True) -> Dict[str, float]:
        cfg = self.cfg
        T = len(self._buf)
        obs = torch.stack([x["obs"] for x in self._buf], dim=0).to(self.device)
        mask = torch.stack([x["mask"] for x in self._buf], dim=0).to(self.device)
        a = torch.stack([x["a"] for x in self._buf], dim=0).to(self.device)
        eta_t = torch.as_tensor(
            [float(x["eta"]) for x in self._buf], device=self.device,
            dtype=torch.float32).unsqueeze(-1)
        rew = torch.stack([x["reward"] for x in self._buf], dim=0).to(self.device)
        done = torch.stack([x["done"] for x in self._buf], dim=0).to(self.device)
        v_s = torch.stack([x["v_s"] for x in self._buf], dim=0).to(self.device)
        v_next = torch.stack([x["v_next"] for x in self._buf], dim=0).to(self.device)
        realized = torch.stack([x["realized"] for x in self._buf], dim=0).to(self.device)
        realized_t2 = torch.stack(
            [x["realized_type2"] for x in self._buf], dim=0).to(self.device)
        B = obs.shape[1]
        N = T * B
        eta_flat = eta_t.expand(T, B).reshape(N, 1)
        obs_f = obs.reshape(N, self.max_agents, self.obs_dim)
        mask_f = mask.reshape(N, self.max_agents)
        lv_f = self._levels(obs_f)
        a_f = a.reshape(N)

        logits = self.actor(obs_f, mask_f, lv_f)
        p_pi = torch.softmax(logits, dim=-1)
        # Behaviour mixture log-prob of the taken categorical action.
        allowed = self._allowed(mask_f)
        u = allowed / allowed.sum(dim=1, keepdim=True).clamp(min=1.0)
        p_mix = (1.0 - eta_flat) * p_pi + eta_flat * u
        logp = p_mix.gather(1, a_f.unsqueeze(1)).squeeze(1).clamp_min(1e-8).log()
        entropy = -(p_pi * p_pi.clamp_min(1e-8).log()).sum(dim=-1)

        # GAE(lambda) over the block using stored per-step critic values
        # (true team reward, no shaping). v_next[t] = V(s_{t+1}).
        adv = torch.zeros_like(rew)
        lastgaelam = torch.zeros_like(rew[0])
        for t in reversed(range(T)):
            nonterminal = 1.0 - done[t]
            delta = rew[t] + cfg.gamma * nonterminal * v_next[t] - v_s[t]
            lastgaelam = (
                delta
                + cfg.gamma * cfg.spawn_gae_lambda * nonterminal * lastgaelam)
            adv[t] = lastgaelam

        adv_flat = adv.reshape(N)
        if cfg.spawn_adv_normalize:
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        actor_loss = (-(logp * adv_flat).mean()
                      - cfg.spawn_entropy * entropy.mean())

        if train_actor:
            self.actor_optim.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), cfg.grad_clip)
            self.actor_optim.step()

        self.update_count += 1

        # Logged metrics (same spawn_head/* naming as SECA-2).
        spawn_a = a_f > 0
        n_spawn = float(spawn_a.float().sum().item())
        chosen_slot = (a_f - 1).clamp(min=0)
        chosen_level = lv_f.gather(1, chosen_slot.unsqueeze(1)).squeeze(1)
        type2_spawn = spawn_a & (chosen_level >= 1.5)
        type1_spawn = spawn_a & (chosen_level < 1.5)
        p_spawn = p_pi[:, 1:].sum(dim=-1)
        type2_slot = (lv_f >= 1.5).float()
        p_type2 = (p_pi[:, 1:] * type2_slot).sum(dim=-1)
        denom_spawn = max(n_spawn, 1.0)
        adv_spawn = (float(adv_flat[spawn_a].mean().item())
                     if bool(spawn_a.any()) else float("nan"))
        adv_nospawn = (float(adv_flat[~spawn_a].mean().item())
                       if bool((~spawn_a).any()) else float("nan"))
        return {
            "spawn_head/p_spawn": float(p_spawn.mean().item()),
            "spawn_head/spawn_rate": float(spawn_a.float().mean().item()),
            "spawn_head/realized_spawn_rate": float(
                realized.float().mean().item()),
            "spawn_head/realized_type2_rate": float(
                realized_t2.float().mean().item()),
            "spawn_head/p_type2": float(p_type2.mean().item()),
            "spawn_head/type2_rate": float(
                type2_spawn.float().sum().item() / denom_spawn),
            "spawn_head/type1_rate": float(
                type1_spawn.float().sum().item() / denom_spawn),
            "spawn_head/explore": float(eta_t.mean().item()),
            "spawn_head/adv": float(adv_flat.mean().item()),
            "spawn_head/adv_spawn": adv_spawn,
            "spawn_head/adv_nospawn": adv_nospawn,
            "spawn_head/abs_adv": float(adv_flat.abs().mean().item()),
            "spawn_head/entropy": float(entropy.mean().item()),
            "spawn_head/value": float(v_s.mean().item()),
            "spawn_head/actor_loss": float(actor_loss.item()),
        }

    # ------------------------------------------------------------------ #
    def state_dict(self) -> Dict[str, object]:
        return {
            "typed": True,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "update_count": self.update_count,
            "critic_update_count": self.critic_update_count,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        if "target_critic" in state:
            self.target_critic.load_state_dict(state["target_critic"])
        else:
            self.target_critic.load_state_dict(self.critic.state_dict())
        if "actor_optim" in state:
            self.actor_optim.load_state_dict(state["actor_optim"])
        if "critic_optim" in state:
            self.critic_optim.load_state_dict(state["critic_optim"])
        self.update_count = int(state.get("update_count", 0))
        self.critic_update_count = int(state.get("critic_update_count", 0))
        self._pending = None
        self._buf = []
