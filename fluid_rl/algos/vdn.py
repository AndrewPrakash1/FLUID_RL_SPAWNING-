"""Flat parameter-shared VDN for variable-population fluid agents.

VDN decomposes the joint action-value as the sum of per-agent Q values over
*active* slots. Because the Predator-Prey reward vector sums to the team's
joint return (and is zero on inactive slots), the VDN target uses the summed
per-agent reward and masks inactive slots out of both sums.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from ..config import AlgoConfig
from ..models.q_networks import AgentQ
from .buffers import Batch


class VDNAgent:
    def __init__(self, obs_dim: int, act_dim: int, cfg: AlgoConfig,
                 device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.act_dim = act_dim
        self.spawn_action = cfg.spawn_action

        self.q = AgentQ(
            obs_dim, act_dim, hidden=cfg.hidden,
            dueling=cfg.dueling, layer_norm=cfg.layer_norm,
        ).to(device)
        self.target_q = AgentQ(
            obs_dim, act_dim, hidden=cfg.hidden,
            dueling=cfg.dueling, layer_norm=cfg.layer_norm,
        ).to(device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.target_q.eval()

        self.optim = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.update_count = 0

    def set_learning_rate(self, lr: float) -> None:
        for group in self.optim.param_groups:
            group["lr"] = float(lr)

    # ------------------------------------------------------------------ #
    def _spawn_biased_random_actions(
        self, batch: int, slots: int, eps_spawn: float
    ) -> torch.Tensor:
        """Random actions with spawn probability eps_spawn (paper Sec. 5.4)."""
        probs = torch.full(
            (self.act_dim,),
            (1.0 - eps_spawn) / (self.act_dim - 1),
            device=self.device)
        probs[self.spawn_action] = eps_spawn
        return torch.multinomial(
            probs.expand(batch * slots, -1), 1
        ).view(batch, slots)

    def select_actions(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        epsilon: float,
        eps_spawn: float,
        evaluate: bool = False,
        spawn_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return int actions (B, M). Inactive slots get action 0.

        ``spawn_override`` (B, M) in {0,1} is supplied by the SECA-2 spawn
        head: SPAWN is then removed from Q's action space (movement only),
        and slots where the override is 1 are set to the spawn action.
        """
        # np.array(..., copy=True): arrays handed back from JAX can be read-only.
        obs_t = torch.as_tensor(
            np.array(obs, dtype=np.float32, copy=True), device=self.device)
        mask_t = torch.as_tensor(
            np.array(mask, dtype=np.float32, copy=True), device=self.device)
        override_t = (None if spawn_override is None else torch.as_tensor(
            np.array(spawn_override, dtype=np.float32, copy=True),
            device=self.device))
        b, m, _ = obs_t.shape

        with torch.no_grad():
            q_values = self.q(obs_t)
            mask_spawn_from_q = (not self.cfg.allow_spawn) or (
                override_t is not None)
            if mask_spawn_from_q:
                q_values = q_values.clone()
                q_values[..., self.spawn_action] = -1e9
            greedy = q_values.argmax(dim=-1)

            if evaluate:
                actions = greedy
            else:
                if self.cfg.allow_spawn and override_t is None:
                    random_actions = self._spawn_biased_random_actions(
                        b, m, eps_spawn)
                else:
                    nonspawn = torch.tensor(
                        [a for a in range(self.act_dim)
                         if a != self.spawn_action],
                        device=self.device)
                    idx = torch.randint(
                        0, nonspawn.numel(), (b, m), device=self.device)
                    random_actions = nonspawn[idx]
                use_random = (
                    torch.rand(b, m, device=self.device) < epsilon
                ) & (mask_t > 0.5)
                actions = torch.where(use_random, random_actions, greedy)

            if override_t is not None:
                spawn_t = torch.full_like(actions, self.spawn_action)
                actions = torch.where(
                    (override_t > 0.5) & (mask_t > 0.5), spawn_t, actions)

            actions = torch.where(mask_t > 0.5, actions,
                                  torch.zeros_like(actions))
        return actions.cpu().numpy().astype(np.int64)

    # ------------------------------------------------------------------ #
    def train_step(self, batch: Batch) -> Dict[str, float]:
        cfg = self.cfg
        q_all = self.q(batch.obs)                              # (B,M,A)
        q_taken = q_all.gather(
            2, batch.actions.unsqueeze(-1)).squeeze(-1)        # (B,M)
        q_tot = (q_taken * batch.mask).sum(dim=1)              # (B,)

        with torch.no_grad():
            next_q = self.target_q(batch.next_obs)
            if (cfg.spawn_head or cfg.typed_spawn_head) and cfg.allow_spawn:
                # SECA-2 / typed head: spawn is controlled by the separate
                # spawn head, so the VDN movement bootstrap must not evaluate
                # future spawns.
                next_q = next_q.clone()
                next_q[..., self.spawn_action] = -1e9
            next_max = next_q.max(dim=-1).values               # (B,M)
            next_tot = (next_max * batch.next_mask).sum(dim=1)
            reward_tot = (batch.rewards * batch.mask).sum(dim=1)
            target = reward_tot + cfg.gamma * (1.0 - batch.done) * next_tot

        loss = F.mse_loss(q_tot, target)

        self.optim.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.q.parameters(), cfg.grad_clip)
        self.optim.step()

        self.update_count += 1
        if self.update_count % cfg.target_update_interval == 0:
            self.target_q.load_state_dict(self.q.state_dict())

        return {
            "loss": float(loss.item()),
            "q_tot": float(q_tot.mean().item()),
            "target_tot": float(target.mean().item()),
            "reward_tot": float(reward_tot.mean().item()),
            "grad_norm": float(grad_norm.item()),
        }

    # ------------------------------------------------------------------ #
    def save(self, path: str, extra: Dict | None = None) -> None:
        payload = {
            "q": self.q.state_dict(),
            "target_q": self.target_q.state_dict(),
            "optim": self.optim.state_dict(),
            "update_count": self.update_count,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def load(self, path: str) -> Dict:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.q.load_state_dict(ckpt["q"])
        self.target_q.load_state_dict(ckpt["target_q"])
        self.optim.load_state_dict(ckpt["optim"])
        self.update_count = ckpt.get("update_count", 0)
        return ckpt
