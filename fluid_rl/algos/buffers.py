"""Fixed-size replay buffer for variable-population (padded-slot) transitions.

A stored transition is one *environment* step: arrays over ``max_agents``
slots plus the active mask. Inactive slots are zero / masked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Batch:
    obs: torch.Tensor        # (B, M, D)
    mask: torch.Tensor       # (B, M)
    actions: torch.Tensor    # (B, M) long
    rewards: torch.Tensor    # (B, M)
    next_obs: torch.Tensor   # (B, M, D)
    next_mask: torch.Tensor  # (B, M)
    done: torch.Tensor       # (B,)

    def to(self, device: str) -> "Batch":
        return Batch(**{k: v.to(device) for k, v in self.__dict__.items()})


class ReplayBuffer:
    def __init__(self, capacity: int, max_agents: int, obs_dim: int, seed: int = 0):
        self.capacity = int(capacity)
        self.m = int(max_agents)
        self.d = int(obs_dim)
        self.rng = np.random.default_rng(seed)
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((capacity, self.m, self.d), dtype=np.float32)
        self.next_obs = np.zeros_like(self.obs)
        self.mask = np.zeros((capacity, self.m), dtype=np.float32)
        self.next_mask = np.zeros_like(self.mask)
        self.actions = np.zeros((capacity, self.m), dtype=np.int64)
        self.rewards = np.zeros((capacity, self.m), dtype=np.float32)
        self.done = np.zeros((capacity,), dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def add_batch(
        self,
        obs: np.ndarray,
        mask: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_obs: np.ndarray,
        next_mask: np.ndarray,
        done: np.ndarray,
    ) -> None:
        """Add B transitions, wrapping around the circular buffer."""
        b = obs.shape[0]
        idx = (self.ptr + np.arange(b)) % self.capacity
        # If the batch crosses the end, split into two contiguous copies.
        first = min(b, self.capacity - self.ptr)
        self._store(idx[:first], obs[:first], mask[:first], actions[:first],
                    rewards[:first], next_obs[:first], next_mask[:first],
                    done[:first])
        if first < b:
            rest = b - first
            idx2 = np.arange(rest)
            self._store(idx2, obs[first:], mask[first:], actions[first:],
                        rewards[first:], next_obs[first:], next_mask[first:],
                        done[first:])
        self.ptr = (self.ptr + b) % self.capacity
        self.size = min(self.capacity, self.size + b)

    def _store(self, idx, obs, mask, actions, rewards, next_obs, next_mask, done):
        self.obs[idx] = obs
        self.mask[idx] = mask
        self.actions[idx] = actions
        self.rewards[idx] = rewards
        self.next_obs[idx] = next_obs
        self.next_mask[idx] = next_mask
        self.done[idx] = done

    def sample(self, batch_size: int, device: str = "cpu") -> Batch:
        idx = self.rng.integers(0, self.size, size=batch_size)
        batch = Batch(
            obs=torch.from_numpy(self.obs[idx]),
            mask=torch.from_numpy(self.mask[idx]),
            actions=torch.from_numpy(self.actions[idx]),
            rewards=torch.from_numpy(self.rewards[idx]),
            next_obs=torch.from_numpy(self.next_obs[idx]),
            next_mask=torch.from_numpy(self.next_mask[idx]),
            done=torch.from_numpy(self.done[idx]),
        )
        return batch.to(device)
