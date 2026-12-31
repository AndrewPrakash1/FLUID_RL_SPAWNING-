"""Tests for the numpy-facing vectorized fluid env wrapper."""

import numpy as np

from fluid_rl.config import EnvConfig
from fluid_rl.envs import FluidVecEnv


def _cfg(**overrides) -> EnvConfig:
    base = dict(
        n_envs=4, grid=7, n_agents=2, n_preys=3, max_agents=4,
        agent_view_mask=5, stack_obs=1, max_steps=20,
        spawn_cost=-1.0, step_cost=0.0, seed=0)
    base.update(overrides)
    return EnvConfig(**base)


def test_reset_shapes_and_initial_mask():
    env = FluidVecEnv(_cfg(), population_explore=False)
    obs, mask = env.reset()
    assert obs.shape == (4, 4, env.obs_dim)
    assert mask.shape == (4, 4)
    assert mask[:, :2].sum() == 8
    assert mask[:, 2:].sum() == 0


def test_step_spawn_lineage_across_batch():
    env = FluidVecEnv(_cfg(), population_explore=False)
    obs, mask = env.reset()
    actions = np.full((4, 4), 4, dtype=np.int64)
    actions[:, 0] = 5  # slot-0 agent spawns in every env
    obs2, mask2, rewards, done, info = env.step(actions)

    assert obs2.shape == obs.shape
    assert rewards.shape == (4, 4)
    assert done.shape == (4,)
    assert info["new_agent_mask"].shape == (4, 4)
    assert info["spawn_parent"].shape == (4, 4)
    # One successful spawn per env (cap 4, start 2, one requester).
    assert float(info["num_spawn"].sum()) == 4.0
    np.testing.assert_array_equal(info["spawn_parent"][:, 2], np.zeros(4))
    np.testing.assert_array_equal(info["new_agent_mask"][:, 2], np.ones(4))
    # Spawn cost makes the joint reward negative in every env.
    assert rewards.sum(axis=1).max() < 0.0


def test_random_rollout_with_auto_reset():
    env = FluidVecEnv(_cfg(max_steps=10), population_explore=True)
    obs, mask = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(60):  # crosses several auto-reset episode boundaries
        actions = rng.integers(0, env.act_dim,
                               size=(env.n_envs, env.max_agents))
        obs, mask, rewards, done, info = env.step(actions)
    assert obs.shape == (4, 4, env.obs_dim)
    assert np.isfinite(obs).all()
    assert np.isfinite(rewards).all()
