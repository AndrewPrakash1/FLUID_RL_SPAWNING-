"""Vectorized numpy-facing wrapper around the vendored JAX fluid environments.

The environment stays in JAX (exact upstream dynamics, jax.vmap batching); the
learning code is PyTorch. Each vectorized step crosses the framework boundary
with small float32/int32 arrays.

One "transition" here is one *environment* transition containing up to
``max_agents`` agent slots; inactive slots are zeroed and masked.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import jax
import jax.numpy as jnp
import numpy as np

from fluid_envs import Foraging, PredatorPrey

from ..config import EnvConfig


def build_predator_prey(cfg: EnvConfig) -> PredatorPrey:
    """Construct the single-agent (unbatched) JAX Predator-Prey env.

    Shared by the vectorized training wrapper and the deterministic eval bank
    so train/eval always use identical dynamics and constructor settings.
    """
    if cfg.name != "predator_prey":
        raise NotImplementedError(
            f"Only predator_prey is wired so far, got {cfg.name!r}")
    return PredatorPrey(
        grid=cfg.grid,
        n_agents=cfg.n_agents,
        n_preys=cfg.n_preys,
        max_agents=cfg.max_agents,
        agent_view_mask=cfg.agent_view_mask,
        stack_obs=cfg.stack_obs,
        easy_capture=cfg.easy_capture,
        penalty=cfg.penalty,
        prey_capture_reward=cfg.prey_capture_reward,
        spawn_cost=cfg.spawn_cost,
        step_cost=cfg.step_cost,
        max_steps=cfg.max_steps,
        scaled_reward=cfg.scaled_reward,
        divide_spawn_cost=cfg.divide_spawn_cost,
        VarA=True,
    )


def build_lbf(cfg: EnvConfig) -> Foraging:
    """Construct the single-agent (unbatched) JAX Fluid LBF env.

    Typed-spawn testbed: initial agents carry levels in ``init_agent_levels``
    (default {1,2}), foods in ``init_food_levels`` (default {2,3,4,5}), and
    every spawn inherits its parent's level (upstream rule), so the high-level
    spawn head's choice of parent slot is also its choice of child type.
    """
    if cfg.name != "lbf":
        raise NotImplementedError(
            f"Expected lbf config, got {cfg.name!r}")
    return Foraging(
        grid_size=list(cfg.grid_size),
        init_num_agents=cfg.init_num_agents,
        max_agents=cfg.max_agents,
        num_food=cfg.num_food,
        max_level=cfg.max_level,
        max_steps=cfg.max_steps,
        agent_view=list(cfg.agent_view),
        init_agent_levels=list(cfg.init_agent_levels),
        init_food_levels=list(cfg.init_food_levels),
        spawn_cost=cfg.spawn_cost,
        step_cost=cfg.step_cost,
        VarA=True,
    )


def build_env(cfg: EnvConfig):
    """Dispatch to the constructor for the configured environment."""
    if cfg.name == "lbf":
        return build_lbf(cfg)
    return build_predator_prey(cfg)


class FluidVecEnv:
    """Batched fluid Predator-Prey with auto-reset, exposing numpy arrays."""

    def __init__(
        self,
        cfg: EnvConfig,
        n_envs: Optional[int] = None,
        population_explore: Optional[bool] = None,
        seed: Optional[int] = None,
    ):
        if cfg.name not in ("predator_prey", "lbf"):
            raise NotImplementedError(
                f"Only predator_prey and lbf are wired so far, got {cfg.name!r}")
        self.cfg = cfg
        self.n_envs = int(n_envs if n_envs is not None else cfg.n_envs)
        self.population_explore = (
            cfg.population_explore if population_explore is None
            else population_explore)

        self.env = build_env(cfg)
        self.max_agents = self.env.max_agents
        self.obs_dim = self.env.obs_dim
        self.act_dim = self.env.act_dim
        self.spawn_action = 6 if cfg.name == "lbf" else 5

        self._rng = jax.random.PRNGKey(
            int(cfg.seed if seed is None else seed))
        # reset(key, population_explore); step(key, state, action)
        self._vm_reset = jax.vmap(self.env.reset, in_axes=(0, None))
        self._vm_step = jax.vmap(self.env.step, in_axes=(0, 0, 0))
        self.state: Any = None

    # ------------------------------------------------------------------ #
    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset all envs. Returns obs (B,M,D) float32, active mask (B,M) float32."""
        self._rng, key = jax.random.split(self._rng)
        keys = jax.random.split(key, self.n_envs)
        (obs, mask), state = self._vm_reset(keys, self.population_explore)
        self.state = state
        return np.asarray(obs, dtype=np.float32), np.asarray(mask, dtype=np.float32)

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Step all envs.

        Args:
            actions: (B, M) integer actions for every slot.
        Returns:
            obs (B,M,D), mask (B,M), rewards (B,M), done (B,) float32, info dict
            with batched arrays (lineage fields included).
        """
        actions_j = jnp.asarray(actions, dtype=jnp.int32)
        self._rng, key = jax.random.split(self._rng)
        keys = jax.random.split(key, self.n_envs)
        (obs, mask), state, rewards, terminal, info = self._vm_step(
            keys, self.state, actions_j)
        self.state = state

        obs_np = np.asarray(obs, dtype=np.float32)
        mask_np = np.asarray(mask, dtype=np.float32)
        rewards_np = np.asarray(rewards, dtype=np.float32)
        # terminal is broadcast across slots; take slot 0.
        done_np = np.asarray(terminal[:, 0], dtype=np.float32)
        info_np = jax.tree.map(lambda x: np.asarray(x), info)
        return obs_np, mask_np, rewards_np, done_np, info_np

    # ------------------------------------------------------------------ #
    def seed(self, seed: int) -> None:
        self._rng = jax.random.PRNGKey(int(seed))
