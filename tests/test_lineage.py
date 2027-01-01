"""Lineage extension tests for the vendored fluid Predator-Prey env.

These pin the parent->child bookkeeping that upstream fluid-envs does not
provide, and that our credit-assignment method depends on.
"""

import jax
import jax.numpy as jnp
import numpy as np

from fluid_envs import PredatorPrey


def _make_env(max_agents=4, n_agents=2):
    return PredatorPrey(
        grid=7,
        n_agents=n_agents,
        n_preys=1,
        max_agents=max_agents,
        agent_view_mask=5,
        stack_obs=1,
        max_steps=100,
        easy_capture=0,
        # PP's cost args are *reward terms added directly*, so penalties are
        # negative (upstream random_rollout uses spawn_cost=-10.0).
        spawn_cost=-1.0,
        step_cost=0.0,
    )


def _spawn_actions(max_agents, spawn_slots):
    actions = np.full((max_agents,), 4, dtype=np.int32)  # 4 = None
    for slot in spawn_slots:
        actions[slot] = 5  # 5 = Spawn
    return jnp.asarray(actions)


def test_reset_lineage_roots():
    env = _make_env()
    key = jax.random.PRNGKey(0)
    (obs, mask), state = env.reset(key, population_explore=False)
    assert obs.shape == (4, env.obs_dim)
    np.testing.assert_array_equal(np.asarray(mask), [1, 1, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.parent_id), [-1, -1, -1, -1])
    np.testing.assert_array_equal(np.asarray(state.birth_step), [0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(state.child_type), [0, 0, 0, 0])


def test_single_spawn_records_edge():
    env = _make_env(max_agents=4, n_agents=2)
    key = jax.random.PRNGKey(1)
    _, state = env.reset(key, population_explore=False)

    actions = _spawn_actions(4, [0])
    (_, _), next_state, rewards, terminal, info = env.step(
        jax.random.PRNGKey(2), state, actions)

    assert float(np.asarray(info["num_spawn"])) == 1.0
    assert int(np.asarray(info["active_agents"])) == 3
    # Child occupies the next inactive slot (2) and is linked to parent 0.
    np.testing.assert_array_equal(np.asarray(info["new_agent_mask"]), [0, 0, 1, 0])
    assert int(np.asarray(info["spawn_parent"])[2]) == 0
    assert int(np.asarray(next_state.parent_id)[2]) == 0
    assert int(np.asarray(next_state.birth_step)[2]) == 1
    # Existing agents keep root lineage.
    assert int(np.asarray(next_state.parent_id)[0]) == -1
    assert int(np.asarray(next_state.parent_id)[1]) == -1
    # The parent's spawn-count indicator incremented.
    np.testing.assert_array_equal(np.asarray(next_state.parents), [1, 0, 0, 0])
    # Spawn cost was charged (team-shared): total reward sum is negative.
    assert float(np.asarray(rewards).sum()) < 0.0
    assert float(np.asarray(terminal)[0]) == 0.0


def test_second_spawn_links_to_correct_parent():
    env = _make_env(max_agents=4, n_agents=2)
    key = jax.random.PRNGKey(3)
    _, state = env.reset(key, population_explore=False)

    # First: agent 0 spawns -> child slot 2.
    _, state, _, _, _ = env.step(
        jax.random.PRNGKey(4), state, _spawn_actions(4, [0]))
    # Second: agent 1 spawns -> child slot 3.
    _, state, _, _, info = env.step(
        jax.random.PRNGKey(5), state, _spawn_actions(4, [1]))

    assert int(np.asarray(info["active_agents"])) == 4
    assert int(np.asarray(info["spawn_parent"])[3]) == 1
    np.testing.assert_array_equal(np.asarray(state.parent_id), [-1, -1, 0, 1])
    np.testing.assert_array_equal(np.asarray(state.birth_step), [0, 0, 1, 2])
    np.testing.assert_array_equal(np.asarray(state.parents), [1, 1, 0, 0])


def test_cap_bounds_simultaneous_spawns_to_first_requester():
    # cap = max_agents = 3, start 2 -> only one spawn slot even if both request.
    env = _make_env(max_agents=3, n_agents=2)
    key = jax.random.PRNGKey(6)
    _, state = env.reset(key, population_explore=False)

    _, next_state, _, _, info = env.step(
        jax.random.PRNGKey(7), state, _spawn_actions(3, [0, 1]))

    assert float(np.asarray(info["num_spawn"])) == 1.0
    assert int(np.asarray(info["active_agents"])) == 3
    # Scan order credits slot 0 first; child slot 2 gets parent 0.
    assert int(np.asarray(info["spawn_parent"])[2]) == 0
    assert int(np.asarray(next_state.parent_id)[2]) == 0
    np.testing.assert_array_equal(np.asarray(next_state.parents), [1, 0, 0])


def test_auto_reset_clears_lineage():
    env = _make_env(max_agents=4, n_agents=2)
    key = jax.random.PRNGKey(8)
    _, state = env.reset(key, population_explore=False)
    # Drive to termination by max steps with no spawns (all None actions).
    actions = jnp.full((4,), 4, dtype=jnp.int32)
    terminal = 0
    for t in range(101):
        _, state, _, terminal, info = env.step(
            jax.random.PRNGKey(100 + t), state, actions)
        terminal = int(np.asarray(terminal)[0])
        if terminal == 1:
            break
    assert terminal == 1
    # The returned state is a fresh episode: lineage reset, counts zeroed.
    np.testing.assert_array_equal(np.asarray(state.parent_id), [-1, -1, -1, -1])
    np.testing.assert_array_equal(np.asarray(state.parents), [0, 0, 0, 0])
    assert int(np.asarray(state.step_count)) == 0
