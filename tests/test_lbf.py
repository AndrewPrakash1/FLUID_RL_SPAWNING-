"""Fluid LBF typed-spawn testbed: lineage, typed controller, and eval tests."""

import jax
import jax.numpy as jnp
import numpy as np
import torch

from fluid_envs import Foraging
from fluid_rl.algos import TypedSpawnController, VDNAgent
from fluid_rl.algos.spawn_head import TypedTeamCritic
from fluid_rl.config import AlgoConfig, EnvConfig
from fluid_rl.envs import FluidVecEnv
from fluid_rl.envs.fluid_vec_env import build_lbf
from fluid_rl.evaluation import evaluate_fixed_bank

SPAWN = 6
NONE = 0


def _make_lbf(max_agents=4, max_steps=100, step_cost=0.025,
              spawn_cost=1.0):
    return Foraging(
        grid_size=[6, 6],
        init_num_agents=2,
        max_agents=max_agents,
        num_food=4,
        max_level=5,
        max_steps=max_steps,
        agent_view=[11, 11],
        init_agent_levels=[1, 2],
        init_food_levels=[2, 3, 4, 5],
        spawn_cost=spawn_cost,
        step_cost=step_cost,
        VarA=True,
    )


def _lbf_env_cfg(**over) -> EnvConfig:
    base = dict(
        name="lbf", n_envs=4, population_explore=False,
        grid_size=[6, 6], init_num_agents=2, num_food=4, max_level=5,
        max_agents=4, agent_view=[11, 11],
        init_agent_levels=[1, 2], init_food_levels=[2, 3, 4, 5],
        spawn_cost=1.0, step_cost=0.025, max_steps=10, seed=0,
    )
    base.update(over)
    return EnvConfig(**base)


def _actions(max_agents, spawn_slots):
    a = np.full((max_agents,), NONE, dtype=np.int32)
    for s in spawn_slots:
        a[s] = SPAWN
    return jnp.asarray(a)


def test_lbf_reset_lineage_and_obs_shape():
    env = _make_lbf()
    (obs, mask), state = env.reset(jax.random.PRNGKey(0), False)
    assert obs.shape == (4, 3 * 4 + 6 * 4 + 2) == (4, 38)
    np.testing.assert_array_equal(np.asarray(mask), [1, 1, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.agent_levels), [1, 2, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.parent_id),
                                  [-1, -1, -1, -1])
    np.testing.assert_array_equal(np.asarray(state.birth_step), [0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.child_type), [1, 2, 0, 0])
    assert float(np.asarray(state.max_pop_cap)) == 4.0
    # level-2 slot's level is readable at the expected observation index.
    level_idx = 3 * 4 + 6 * 1 + 2
    assert float(np.asarray(obs)[1, level_idx]) == 2.0


def test_lbf_type2_spawn_from_level2_parent():
    env = _make_lbf()
    _, state = env.reset(jax.random.PRNGKey(1), False)
    (_, _), next_state, rewards, terminal, info = env.step(
        jax.random.PRNGKey(2), state, _actions(4, [1]))
    np.testing.assert_array_equal(np.asarray(info["new_agent_mask"]),
                                  [0, 0, 1, 0])
    assert int(np.asarray(info["spawn_parent"])[2]) == 1
    assert int(np.asarray(info["spawn_parent"])[0]) == -1
    assert int(np.asarray(info["num_spawn"])) == 1
    np.testing.assert_array_equal(np.asarray(info["child_type"]),
                                  [1, 2, 2, 0])
    np.testing.assert_array_equal(np.asarray(next_state.agent_levels),
                                  [1, 2, 2, 0])
    np.testing.assert_array_equal(np.asarray(next_state.parent_id),
                                  [-1, -1, 1, -1])
    np.testing.assert_array_equal(np.asarray(next_state.birth_step),
                                  [0, 0, 1, 0])
    np.testing.assert_array_equal(np.asarray(next_state.agent_parents), [0, 1, 0, -1])
    # spawn cost 1.0 + step cost 0.025 on the 2 pre-spawn agents.
    assert abs(float(np.asarray(rewards).sum()) - (-1.05)) < 1e-5
    assert float(np.asarray(terminal)[0]) == 0.0
    assert int(np.asarray(info["active_agents"])) == 3


def test_lbf_type1_spawn_from_level1_parent():
    env = _make_lbf()
    _, state = env.reset(jax.random.PRNGKey(3), False)
    _, next_state, _, _, info = env.step(
        jax.random.PRNGKey(4), state, _actions(4, [0]))
    np.testing.assert_array_equal(np.asarray(next_state.agent_levels),
                                  [1, 2, 1, 0])
    np.testing.assert_array_equal(np.asarray(info["child_type"]),
                                  [1, 2, 1, 0])
    assert int(np.asarray(info["spawn_parent"])[2]) == 0
    assert int(np.asarray(next_state.parent_id)[2]) == 0


def test_lbf_two_sequential_spawns_link_each_parent():
    env = _make_lbf()
    _, state = env.reset(jax.random.PRNGKey(5), False)
    _, state, _, _, _ = env.step(
        jax.random.PRNGKey(6), state, _actions(4, [0]))
    _, state, _, _, info = env.step(
        jax.random.PRNGKey(7), state, _actions(4, [1]))
    assert int(np.asarray(info["active_agents"])) == 4
    assert int(np.asarray(info["spawn_parent"])[3]) == 1
    np.testing.assert_array_equal(np.asarray(state.parent_id), [-1, -1, 0, 1])
    np.testing.assert_array_equal(np.asarray(state.birth_step), [0, 0, 1, 2])
    np.testing.assert_array_equal(np.asarray(state.agent_levels),
                                  [1, 2, 1, 2])
    np.testing.assert_array_equal(np.asarray(state.child_type), [1, 2, 1, 2])


def test_lbf_simultaneous_requests_cap_credits_slot0():
    env = _make_lbf(max_agents=3)
    _, state = env.reset(jax.random.PRNGKey(8), False)
    _, next_state, _, _, info = env.step(
        jax.random.PRNGKey(9), state, _actions(3, [0, 1]))
    assert float(np.asarray(info["num_spawn"])) == 1.0
    assert int(np.asarray(info["active_agents"])) == 3
    assert int(np.asarray(info["spawn_parent"])[2]) == 0
    assert int(np.asarray(next_state.parent_id)[2]) == 0
    np.testing.assert_array_equal(np.asarray(next_state.agent_parents), [1, 0, 0])


def test_lbf_auto_reset_clears_lineage_and_reports_length():
    env = _make_lbf(max_steps=3, step_cost=0.0, spawn_cost=1.0)
    _, state = env.reset(jax.random.PRNGKey(10), False)
    _, state, _, _, _ = env.step(
        jax.random.PRNGKey(11), state, _actions(4, [1]))
    assert int(np.asarray(state.parent_id)[2]) == 1
    actions = jnp.full((4,), NONE, dtype=jnp.int32)
    for t in range(2):
        _, state, _, terminal, info = env.step(
            jax.random.PRNGKey(12 + t), state, actions)
    assert int(np.asarray(terminal)[0]) == 1
    assert float(np.asarray(info["returned_episode"])) == 1.0
    assert float(np.asarray(info["returned_episode_lengths"])) == 3.0
    # state is the fresh auto-reset episode.
    np.testing.assert_array_equal(np.asarray(state.parent_id),
                                  [-1, -1, -1, -1])
    np.testing.assert_array_equal(np.asarray(state.agent_levels), [1, 2, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.agent_parents), [0, 0, -1, -1])
    assert int(np.asarray(state.step)) == 0


def test_lbf_vec_env_canonical_info():
    cfg = _lbf_env_cfg()
    env = FluidVecEnv(cfg, population_explore=False, seed=0)
    assert env.spawn_action == 6 and env.act_dim == 7
    obs, mask = env.reset()
    assert obs.shape == (4, 4, 38)
    np.testing.assert_array_equal(mask[:, :2], np.ones((4, 2)))
    actions = np.zeros((4, 4), dtype=np.int64)
    actions[:, 1] = SPAWN
    obs2, mask2, rewards, done, info = env.step(actions)
    assert obs2.shape == obs.shape
    for key in ("new_agent_mask", "spawn_parent", "child_type", "parent_id",
                "birth_step", "caught_prey", "prey_alive", "active_agents",
                "returned_episode_returns", "returned_episode_lengths"):
        assert key in info, key
    np.testing.assert_array_equal(info["new_agent_mask"][:, 2],
                                  np.ones(4))
    np.testing.assert_array_equal(info["spawn_parent"][:, 2],
                                  np.ones(4))
    np.testing.assert_array_equal(info["child_type"][:, 2],
                                  np.full(4, 2.0))
    assert rewards.sum(axis=1).max() < 0.0


def _algo(**over) -> AlgoConfig:
    base = dict(
        gamma=0.9, hidden=32, dueling=False, layer_norm=False,
        allow_spawn=True, typed_spawn_head=True, spawn_block_steps=4,
        spawn_head_lr=1e-2, spawn_head_hidden=32, spawn_entropy=0.01,
        spawn_warmup_env_steps=0, spawn_action=6,
    )
    base.update(over)
    return AlgoConfig(**base)


def _fake_lbf_obs(b, m, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(0, 1, size=(b, m, 38)).astype("float32")
    # zero inactive rows; active first two slots get levels 1 and 2
    mask = np.zeros((b, m), dtype="float32")
    mask[:, :2] = 1.0
    obs *= mask[:, :, None]
    for slot, lvl in ((0, 1.0), (1, 2.0)):
        idx = 3 * 4 + 6 * slot + 2
        obs[:, slot, idx] = lvl
    return obs, mask


def test_typed_controller_acts_and_updates_block():
    torch.manual_seed(0)
    ctrl = TypedSpawnController(38, 4, _algo(), "cpu")
    b, m = 3, 4
    obs, mask = _fake_lbf_obs(b, m)
    g = ctrl.act(obs, mask, evaluate=False, spawn_explore=0.1)
    assert g.shape == (b, m)
    assert ((g == 0) | (g == 1)).all()
    assert (g[:, 2:] == 0).all()
    assert g.sum(axis=1).max() <= 1
    g_eval = ctrl.act(obs, mask, evaluate=True)
    assert (ctrl.act(obs, mask, evaluate=True) == g_eval).all()
    assert (g_eval[:, 2:] == 0).all()

    before = [p.detach().clone() for p in ctrl.actor.parameters()]
    cbefore = [p.detach().clone() for p in ctrl.critic.parameters()]
    metrics = {}
    for t in range(4):
        ctrl.act(obs, mask, evaluate=False, spawn_explore=0.05)
        r = np.zeros((b, m), dtype="float32")
        r[:, 0] = -0.5
        info = {
            "new_agent_mask": np.zeros((b, m), dtype="float32"),
            "child_type": np.zeros((b, m), dtype="float32"),
        }
        metrics = ctrl.observe(r, obs, mask, np.zeros(b, dtype="float32"),
                               info, train_actor=True)
    assert ctrl.update_count == 1
    for k in ("spawn_head/p_spawn", "spawn_head/spawn_rate",
              "spawn_head/p_type2", "spawn_head/type2_rate",
              "spawn_head/adv", "spawn_head/actor_loss",
              "spawn_head/critic_loss", "spawn_head/value"):
        assert k in metrics and np.isfinite(metrics[k]), k
    after = list(ctrl.actor.parameters())
    cafter = list(ctrl.critic.parameters())
    assert any(not torch.equal(a, b_) for a, b_ in zip(before, after))
    assert any(not torch.equal(a, b_) for a, b_ in zip(cbefore, cafter))

    # Save/load round trip preserves predictions.
    sd = ctrl.state_dict()
    ctrl2 = TypedSpawnController(38, 4, _algo(), "cpu")
    ctrl2.load_state_dict(sd)
    g2 = ctrl2.act(obs, mask, evaluate=True)
    g3 = ctrl.act(obs, mask, evaluate=True)
    assert (g2 == g3).all()
    assert ctrl2.update_count == 1


def test_typed_controller_warmup_freezes_actor():
    torch.manual_seed(1)
    ctrl = TypedSpawnController(38, 4, _algo(spawn_warmup_env_steps=10**9),
                                "cpu")
    obs, mask = _fake_lbf_obs(2, 4, seed=2)
    before = [p.detach().clone() for p in ctrl.actor.parameters()]
    cbefore = [p.detach().clone() for p in ctrl.critic.parameters()]
    for t in range(4):
        ctrl.act(obs, mask, evaluate=False, spawn_explore=0.05)
        info = {"new_agent_mask": np.zeros((2, 4), "float32"),
                "child_type": np.zeros((2, 4), "float32")}
        ctrl.observe(np.zeros((2, 4), "float32"), obs, mask,
                     np.zeros(2, "float32"), info, train_actor=False)
    assert all(torch.equal(a, b_) for a, b_ in zip(before, ctrl.actor.parameters()))
    assert any(not torch.equal(a, b_) for a, b_ in
               zip(cbefore, ctrl.critic.parameters()))


def test_lbf_eval_bank_with_typed_controller():
    torch.manual_seed(0)
    cfg = _lbf_env_cfg()
    env = build_lbf(cfg)
    algo = _algo()
    agent = VDNAgent(env.obs_dim, env.act_dim, algo, "cpu")
    ctrl = TypedSpawnController(env.obs_dim, env.max_agents, algo, "cpu",
                                slot_level_indices=[
                                    3 * 4 + 6 * i + 2 for i in range(4)],
                                spawn_action=6)
    r1 = evaluate_fixed_bank(agent, cfg, n_episodes=4, seed_base=7,
                             controller=ctrl, return_episodes=True)
    r2 = evaluate_fixed_bank(agent, cfg, n_episodes=4, seed_base=7,
                             controller=ctrl, return_episodes=True)
    assert r1["n_episodes"] == 4
    for key in ("return_mean", "return_se", "spawn_mean",
                "type1_spawn_mean", "type2_spawn_mean",
                "optimal_spawn_rate", "spawn_time_mean", "success_rate",
                "captures_mean", "final_agents_mean", "length_mean"):
        assert key in r1, key
    assert [e["return"] for e in r1["episodes"]] == \
           [e["return"] for e in r2["episodes"]]
    ep = r1["episodes"][0]
    for key in ("return", "length", "spawns", "type1_spawns",
                "type2_spawns", "first_spawn_step", "optimal_spawn",
                "final_agents", "captures", "success"):
        assert key in ep, key
    assert ep["length"] <= 10.0

    # A hand-forced spawn from the level-2 parent at step 0 yields exactly one
    # level-2 child: optimal_spawn flag semantics.
    rng = jax.random.split(jax.random.PRNGKey(7), 1)
    (obs0, mask0), state0 = jax.vmap(env.reset, in_axes=(0, None))(rng, False)
    actions = np.zeros((1, 4), dtype=np.int64)
    actions[0, 1] = SPAWN
    sk = jax.vmap(jax.random.fold_in, in_axes=(0, None))(rng, 1)
    (_, _), _, _, _, info = jax.vmap(env.step)(
        sk, state0, jnp.asarray(actions))
    nm = np.asarray(info["new_agent_mask"])
    ct = np.asarray(info["child_type"])
    assert nm.sum() == 1.0
    assert ((nm > 0.5) & (ct >= 1.5)).sum() == 1.0
