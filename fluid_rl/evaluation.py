"""Deterministic fixed-seed evaluation bank.

The training-time ``evaluate`` advanced the environment's own RNG stream, so
different checkpoints — and different runs whose policies terminated episodes
at different times — were scored on *different prey layouts*. Across-batch
layout variance (SD ~5.3 return in the baseline) dwarfed within-batch SE.

This evaluator fixes one bank of ``K`` episode seeds. Every checkpoint and
every run is evaluated on the exact same layouts: each bank member is reset
with an explicit key and stepped with keys derived by ``fold_in(reset_key, t)``,
independent of policy behavior. Episodes run as one vectorized batch and each
env contributes its first completed episode only (later auto-resets ignored).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .algos.vdn import VDNAgent
from .config import EnvConfig
from .envs.fluid_vec_env import build_env

DEFAULT_BANK_SEED = 20270101


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def _se(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return float(np.std(xs, ddof=1) / math.sqrt(len(xs)))


@torch.no_grad()
def evaluate_fixed_bank(
    agent: VDNAgent,
    env_cfg: EnvConfig,
    n_episodes: int = 128,
    seed_base: int = DEFAULT_BANK_SEED,
    env=None,
    return_episodes: bool = False,
    controller=None,
) -> Dict[str, object]:
    """Greedy evaluation on a fixed bank of layouts.

    Returns the same summary keys as the old evaluator (plus per-episode
    ``episodes`` records). ``n_episodes`` envs are batched and each runs one
    episode of at most ``env_cfg.max_steps`` steps. Pass a reused ``env``
    instance during training to avoid re-tracing JIT for every checkpoint.
    """
    if env is None:
        env = build_env(env_cfg)
    k = int(n_episodes)

    reset_keys = jax.random.split(jax.random.PRNGKey(seed_base), k)
    (obs, mask), state = jax.vmap(env.reset, in_axes=(0, None))(
        reset_keys, False)

    active = np.ones(k, dtype=bool)
    ep_spawn = np.zeros(k, dtype=np.float64)
    ep_caught = np.zeros(k, dtype=np.float64)
    ep_type1 = np.zeros(k, dtype=np.float64)
    ep_type2 = np.zeros(k, dtype=np.float64)
    ep_first_spawn = np.full(k, -1.0, dtype=np.float64)
    records: List[Optional[dict]] = [None] * k

    for t in range(env.max_steps):
        if controller is not None:
            g = controller.act(np.asarray(obs), np.asarray(mask), evaluate=True)
            actions = agent.select_actions(
                np.asarray(obs), np.asarray(mask), 0.0, 0.0, evaluate=True,
                spawn_override=g)
        else:
            actions = agent.select_actions(
                np.asarray(obs), np.asarray(mask), 0.0, 0.0, evaluate=True)

        # Deterministic per-(episode, step) keys from the fixed reset keys.
        step_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(
            reset_keys, t + 1)
        (obs, mask), state, _rewards, terminal, info = jax.vmap(env.step)(
            step_keys, state, jnp.asarray(actions))

        new_mask = np.asarray(info["new_agent_mask"])
        new_spawn = new_mask.sum(axis=1)
        caught = np.asarray(info["caught_prey"])
        ep_spawn += np.where(active, new_spawn, 0.0)
        ep_caught += np.where(active, caught, 0.0)
        if "child_type" in info:
            ctype = np.asarray(info["child_type"])
            is_new = new_mask > 0.5
            ep_type1 += np.where(
                active, (is_new & (ctype < 1.5)).sum(axis=1), 0.0)
            ep_type2 += np.where(
                active, (is_new & (ctype >= 1.5)).sum(axis=1), 0.0)
            just_spawned = active & (ep_first_spawn < 0) & (new_spawn > 0.5)
            ep_first_spawn = np.where(just_spawned, float(t + 1), ep_first_spawn)

        done = np.asarray(terminal[:, 0]) > 0.5
        prey_alive = np.asarray(info["prey_alive"])
        for i in range(k):
            if active[i] and done[i]:
                records[i] = {
                    "return": float(np.asarray(
                        info["returned_episode_returns"])[i]),
                    "length": float(np.asarray(
                        info["returned_episode_lengths"])[i]),
                    "spawns": float(ep_spawn[i]),
                    "type1_spawns": float(ep_type1[i]),
                    "type2_spawns": float(ep_type2[i]),
                    "first_spawn_step": float(ep_first_spawn[i]),
                    "optimal_spawn": 1.0 if (
                        ep_spawn[i] == 1.0 and ep_type2[i] == 1.0) else 0.0,
                    "final_agents": float(np.asarray(
                        info["active_agents"])[i]),
                    "captures": float(ep_caught[i]),
                    "success": 1.0 if float(prey_alive[i].sum()) == 0.0 else 0.0,
                }
                active[i] = False

        if not active.any():
            break

    # max_steps always terminates, so every record should be filled; guard anyway.
    episodes = [r for r in records if r is not None]
    returns = [r["return"] for r in episodes]
    spawn_steps = [r["first_spawn_step"] for r in episodes
                   if r["first_spawn_step"] >= 0]
    summary = {
        "return_mean": _mean(returns),
        "return_se": _se(returns),
        "length_mean": _mean([r["length"] for r in episodes]),
        "spawn_mean": _mean([r["spawns"] for r in episodes]),
        "final_agents_mean": _mean([r["final_agents"] for r in episodes]),
        "captures_mean": _mean([r["captures"] for r in episodes]),
        "success_rate": _mean([r["success"] for r in episodes]),
        "type1_spawn_mean": _mean([r["type1_spawns"] for r in episodes]),
        "type2_spawn_mean": _mean([r["type2_spawns"] for r in episodes]),
        "optimal_spawn_rate": _mean([r["optimal_spawn"] for r in episodes]),
        "spawn_time_mean": _mean(spawn_steps),
        "n_episodes": float(len(episodes)),
    }
    if return_episodes:
        summary["episodes"] = episodes
    return summary
