"""Tests for the SECA-2 separate spawn head + team critic."""

import numpy as np
import torch

from fluid_rl.algos.spawn_head import (
    SpawnController, shaped_agent_rewards, shaped_team_reward)
from fluid_rl.algos.vdn import VDNAgent
from fluid_rl.config import AlgoConfig, EnvConfig
from fluid_rl.envs.fluid_vec_env import build_predator_prey
from fluid_rl.evaluation import evaluate_fixed_bank


def _algo(**over) -> AlgoConfig:
    base = dict(hidden=32, dueling=False, layer_norm=False,
                spawn_head=True, spawn_head_lr=1e-2, spawn_head_hidden=32)
    base.update(over)
    return AlgoConfig(**base)


def test_controller_act_masks_inactive_and_updates():
    torch.manual_seed(0)
    obs_dim, b, m = 12, 4, 5
    ctrl = SpawnController(obs_dim, _algo(), "cpu")
    obs = torch.randn(b, m, obs_dim).numpy().astype("float32")
    mask = np.array([[1, 1, 0, 0, 0],
                     [1, 1, 1, 0, 0],
                     [1, 1, 1, 1, 0],
                     [1, 1, 1, 1, 1]], dtype="float32")

    g = ctrl.act(obs, mask, evaluate=False)
    assert g.shape == (b, m)
    assert ((g == 0) | (g == 1)).all()
    assert (g[mask < 0.5] == 0).all()

    # Greedy mode is deterministic and equals sigmoid >= 0.5 on active slots.
    g_eval = ctrl.act(obs, mask, evaluate=True)
    probs = ctrl.spawn_probs(obs, mask)
    assert (g_eval == (probs >= 0.5).astype(np.int64)).all()
    assert (g_eval[mask < 0.5] == 0).all()
    assert (ctrl.act(obs, mask, evaluate=True) == g_eval).all()

    # A step with sampled actions trains actor + critic and returns metrics.
    g = ctrl.act(obs, mask, evaluate=False)
    before = [p.detach().clone() for p in ctrl.actor.parameters()]
    rewards = np.zeros((b, m), dtype="float32")
    rewards[:, 0] = -1.0
    next_obs = obs.copy()
    next_mask = mask.copy()
    done = np.zeros(b, dtype="float32")
    metrics = ctrl.update(rewards, next_obs, next_mask, done)
    assert ctrl.update_count == 1
    for k in ("spawn_head/adv", "spawn_head/p_spawn",
              "spawn_head/actor_loss", "spawn_head/critic_loss"):
        assert k in metrics and np.isfinite(metrics[k])
    after = list(ctrl.actor.parameters())
    assert any(not torch.equal(a, b_) for a, b_ in zip(before, after))


def test_potential_shaping_amortises_block_value():
    phi = [0.0, 0.0, 0.0, 13.75, 27.5, 41.25, 46.79]
    gamma = 0.99
    m = 6
    mask = torch.zeros(1, m)
    mask[0, :2] = 1.0
    r = torch.tensor([-10.0])
    done = torch.zeros(1)
    shaped = []
    for n in (2, 3, 4, 5):
        pm = torch.zeros(1, m)
        pm[0, :n] = 1.0
        nm = torch.zeros(1, m)
        nm[0, :n + 1] = 1.0
        shaped.append(float(shaped_team_reward(
            r, pm, nm, done, phi, gamma).item()))
    # Spawns 1-3 positive (~+3.6 net), 4th negative (~-4.5 net).
    assert all(v > 3.0 for v in shaped[:3]), shaped
    assert shaped[3] < -4.0, shaped
    # Terminal transition: next-state potential is zeroed -> unshaped.
    out_done = shaped_team_reward(r, mask, torch.ones(1, m), torch.ones(1),
                                  phi, gamma)
    assert torch.allclose(out_done, r)
    # Empty potential = identity.
    assert torch.allclose(shaped_team_reward(r, mask, mask, done, [], gamma), r)


def test_agent_reward_shaping_sums_to_team_shaping():
    phi = [0.0, 0.0, 0.0, 13.75, 27.5, 41.25, 46.79]
    gamma = 0.99
    b, m = 3, 6
    mask = torch.zeros(b, m)
    next_mask = torch.zeros(b, m)
    rewards = torch.zeros(b, m)
    done = torch.zeros(b)
    # b=0: spawn 2 -> 3, b=1: spawn 5 -> 6, b=2: terminal.
    mask[0, :2] = 1.0; next_mask[0, :3] = 1.0
    mask[1, :5] = 1.0; next_mask[1, :6] = 1.0
    mask[2, :2] = 1.0; next_mask[2, :2] = 1.0; done[2] = 1.0
    rewards[0, :2] = torch.tensor([-10.0, 0.0])
    rewards[1, :5] = torch.tensor([-10.0, 0.0, 0.0, 0.0, 1.0])
    rewards[2, :2] = torch.tensor([0.5, 0.0])
    out = shaped_agent_rewards(
        rewards, mask, next_mask, done, phi, gamma)
    r_team = (rewards * mask).sum(-1)
    ref = shaped_team_reward(r_team, mask, next_mask, done, phi, gamma)
    assert torch.allclose((out * mask).sum(-1), ref, atol=1e-5)
    # Inactive slots stay exactly zero.
    assert (out[mask < 0.5] == 0).all()
    # First valid block spawn (2->3) has positive shaped team reward.
    assert ref[0] > 3.0
    # 6th agent (5->6) is negative after -10 cost.
    assert ref[1] < -3.0


def test_exploration_floor_and_critic_warmup():
    torch.manual_seed(0)
    obs_dim, b, m = 8, 32, 4
    ctrl = SpawnController(obs_dim, _algo(), "cpu")
    obs = torch.randn(b, m, obs_dim).numpy().astype("float32")
    mask = np.ones((b, m), dtype="float32")
    mask[:, 2:] = 0.0

    # With eta=1 the behaviour is uniform random on active slots only.
    g = ctrl.act(obs, mask, spawn_explore=1.0)
    assert (g[mask < 0.5] == 0).all()
    assert g[mask > 0.5].mean() > 0.2

    # Warm-up: actor untouched, critic still trained, metrics finite.
    before_a = [p.detach().clone() for p in ctrl.actor.parameters()]
    before_c = [p.detach().clone() for p in ctrl.critic.parameters()]
    ctrl.act(obs, mask, spawn_explore=0.04)
    rewards = np.zeros((b, m), dtype="float32")
    rewards[:, 0] = -1.0
    metrics = ctrl.update(rewards, obs.copy(), mask.copy(),
                          np.zeros(b, dtype="float32"), train_actor=False)
    assert all(torch.equal(p, q) for p, q in zip(
        before_a, ctrl.actor.parameters()))
    assert any(not torch.equal(p, q) for p, q in zip(
        before_c, ctrl.critic.parameters()))
    assert "spawn_head/explore" in metrics
    assert metrics["spawn_head/explore"] == 0.04


def test_controller_save_load_roundtrip():
    torch.manual_seed(0)
    ctrl = SpawnController(10, _algo(), "cpu")
    obs = np.random.randn(3, 4, 10).astype("float32")
    mask = np.ones((3, 4), dtype="float32")
    g0 = ctrl.act(obs, mask, evaluate=True)

    sd = ctrl.state_dict()
    ctrl2 = SpawnController(10, _algo(), "cpu")
    ctrl2.load_state_dict(sd)
    g1 = ctrl2.act(obs, mask, evaluate=True)
    assert (g0 == g1).all()
    assert np.allclose(ctrl.spawn_probs(obs, mask),
                       ctrl2.spawn_probs(obs, mask))


def test_vdn_spawn_override_masks_spawn_from_movement_q():
    torch.manual_seed(0)
    env = build_predator_prey(EnvConfig(
        n_envs=4, grid=6, n_agents=2, n_preys=2, max_agents=4,
        agent_view_mask=5, stack_obs=1, max_steps=10, spawn_cost=-1.0,
        step_cost=0.0, seed=0))
    agent = VDNAgent(env.obs_dim, env.act_dim,
                     AlgoConfig(hidden=32, dueling=False, layer_norm=False),
                     "cpu")
    b, m = 5, env.max_agents
    obs = np.random.randn(b, m, env.obs_dim).astype("float32")
    mask = np.ones((b, m), dtype="float32")
    mask[:, 2:] = 0.0
    override = np.zeros((b, m), dtype=np.int64)
    override[0, 0] = 1
    override[0, 3] = 1  # inactive slot: must stay 0, not spawn
    override[2, 1] = 1

    for evaluate in (True, False):
        actions = agent.select_actions(
            obs, mask, 1.0, 0.0, evaluate=evaluate,
            spawn_override=override)
        assert (actions[mask < 0.5] == 0).all()
        spawn = actions == agent.spawn_action
        assert (spawn == (override.astype(bool) & (mask > 0.5))).all()
        # With spawn_override present, movement never emits SPAWN on its own
        # (only the override slots do -- checked above for both eps modes).
        actions2 = agent.select_actions(obs, mask, 1.0, 0.0,
                                        evaluate=evaluate, spawn_override=0 * override)
        assert (actions2 != agent.spawn_action).all()


def test_eval_bank_with_controller_is_deterministic():
    torch.manual_seed(0)
    env_cfg = EnvConfig(
        n_envs=4, grid=6, n_agents=2, n_preys=2, max_agents=3,
        agent_view_mask=5, stack_obs=1, max_steps=10, spawn_cost=-1.0,
        step_cost=0.0, seed=0)
    env = build_predator_prey(env_cfg)
    agent = VDNAgent(env.obs_dim, env.act_dim,
                     AlgoConfig(hidden=32, dueling=False, layer_norm=False),
                     "cpu")
    ctrl = SpawnController(env.obs_dim, _algo(), "cpu")
    r1 = evaluate_fixed_bank(agent, env_cfg, n_episodes=4, seed_base=7,
                             controller=ctrl)
    r2 = evaluate_fixed_bank(agent, env_cfg, n_episodes=4, seed_base=7,
                             controller=ctrl)
    assert r1["return_mean"] == r2["return_mean"]
    assert r1["n_episodes"] == 4
    assert np.isfinite(r1["return_mean"])
