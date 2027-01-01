"""Tests for the deterministic eval bank and the spawn-mask control."""

import numpy as np
import torch

from fluid_rl.algos.vdn import VDNAgent
from fluid_rl.config import AlgoConfig, EnvConfig
from fluid_rl.evaluation import evaluate_fixed_bank


def _tiny_env_cfg(**over) -> EnvConfig:
    base = dict(
        n_envs=4, grid=6, n_agents=2, n_preys=2, max_agents=3,
        agent_view_mask=5, stack_obs=1, max_steps=15,
        spawn_cost=-1.0, step_cost=0.0, seed=0)
    base.update(over)
    return EnvConfig(**base)


def _agent(obs_dim: int, act_dim: int, allow_spawn: bool = True) -> VDNAgent:
    cfg = AlgoConfig(hidden=32, dueling=False, layer_norm=False,
                     allow_spawn=allow_spawn)
    torch.manual_seed(0)
    return VDNAgent(obs_dim, act_dim, cfg, "cpu")


def test_fixed_bank_is_deterministic_across_calls():
    env_cfg = _tiny_env_cfg()
    # obs_dim for this env config: build via the evaluator's env indirectly.
    from fluid_rl.envs.fluid_vec_env import build_predator_prey
    env = build_predator_prey(env_cfg)
    agent = _agent(env.obs_dim, env.act_dim)

    r1 = evaluate_fixed_bank(agent, env_cfg, n_episodes=6, seed_base=42,
                             return_episodes=True)
    r2 = evaluate_fixed_bank(agent, env_cfg, n_episodes=6, seed_base=42,
                             return_episodes=True)

    assert r1["n_episodes"] == 6
    assert np.isfinite(r1["return_mean"])
    assert [e["return"] for e in r1["episodes"]] == \
           [e["return"] for e in r2["episodes"]]
    assert r1["return_mean"] == r2["return_mean"]


def test_different_bank_seed_changes_layouts():
    env_cfg = _tiny_env_cfg()
    from fluid_rl.envs.fluid_vec_env import build_predator_prey
    env = build_predator_prey(env_cfg)
    agent = _agent(env.obs_dim, env.act_dim)
    r1 = evaluate_fixed_bank(agent, env_cfg, 8, seed_base=1,
                             return_episodes=True)
    r2 = evaluate_fixed_bank(agent, env_cfg, 8, seed_base=2,
                             return_episodes=True)
    # Random untrained policy + different layouts should not be identical.
    assert [e["return"] for e in r1["episodes"]] != \
           [e["return"] for e in r2["episodes"]]


def test_spawn_mask_never_selects_spawn():
    env_cfg = _tiny_env_cfg()
    from fluid_rl.envs.fluid_vec_env import build_predator_prey
    env = build_predator_prey(env_cfg)
    agent = _agent(env.obs_dim, env.act_dim, allow_spawn=False)

    obs = np.random.randn(5, env.max_agents, env.obs_dim).astype("float32")
    mask = np.ones((5, env.max_agents), dtype="float32")
    for evaluate in (True, False):
        actions = agent.select_actions(obs, mask, 1.0, 0.1, evaluate=evaluate)
        assert (actions != 5).all()
