"""Parameter-shared per-agent Q networks for the flat VDN baseline."""

from __future__ import annotations

import torch
import torch.nn as nn


class AgentQ(nn.Module):
    """MLP (optionally dueling) mapping one agent observation to action values."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 128,
        dueling: bool = True,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.act_dim = act_dim
        self.dueling = dueling

        def block(in_dim: int, out_dim: int) -> nn.Sequential:
            layers = [nn.Linear(in_dim, out_dim)]
            if layer_norm:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.ReLU())
            return nn.Sequential(*layers)

        self.trunk = nn.Sequential(
            block(obs_dim, hidden),
            block(hidden, hidden),
        )
        if dueling:
            self.value_head = nn.Linear(hidden, 1)
            self.adv_head = nn.Linear(hidden, act_dim)
        else:
            self.q_head = nn.Linear(hidden, act_dim)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=float(2 ** 0.5))
                nn.init.zeros_(m.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (..., obs_dim) -> q: (..., act_dim)."""
        h = self.trunk(obs)
        if self.dueling:
            value = self.value_head(h)
            adv = self.adv_head(h)
            return value + adv - adv.mean(dim=-1, keepdim=True)
        return self.q_head(h)
