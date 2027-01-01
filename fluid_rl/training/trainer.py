"""Flat VDN training loop for the fluid Predator-Prey baseline.

Responsibilities:
* vectorized JAX env <-> PyTorch agent stepping,
* replay + VDN updates,
* episode / spawn-event / lineage logging (CSV + JSONL),
* periodic greedy evaluation,
* orx run-contract progress lines (``::orx::``) with a safe fallback.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from typing import Dict, List, Optional

import numpy as np
import torch

from ..algos import ReplayBuffer, VDNAgent, SpawnController
from ..algos.spawn_head import shaped_agent_rewards
from ..config import TrainConfig
from ..envs import FluidVecEnv
from ..envs.fluid_vec_env import build_predator_prey
from ..evaluation import evaluate_fixed_bank

try:  # vendored at repo root; a missing helper must never stop training
    import orx_run as orx
except Exception:  # pragma: no cover - fallback outside an orx run
    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *a, **k):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _OrxFallback:
        @staticmethod
        def plan(_stages):
            return None

        @staticmethod
        def progress(*_a, **_k):
            return _Off()

    orx = _OrxFallback()


# --------------------------------------------------------------------------- #
# Schedules
# --------------------------------------------------------------------------- #
def epsilon_at(env_step: int, cfg: TrainConfig) -> float:
    a = cfg.algo
    frac = min(1.0, env_step / max(1, a.eps_decay_env_steps))
    return a.eps_start + frac * (a.eps_final - a.eps_start)


def spawn_epsilon_at(env_step: int, cfg: TrainConfig) -> float:
    a = cfg.algo
    frac = min(1.0, env_step / max(1, a.eps_spawn_ramp_env_steps))
    return a.eps_spawn_max * frac


def learning_rate_at(env_step: int, cfg: TrainConfig) -> float:
    """Linear LR decay from lr to lr_min over the whole run (paper schedule)."""
    a = cfg.algo
    frac = min(1.0, env_step / max(1, cfg.total_env_steps))
    return a.lr + frac * (a.lr_min - a.lr)


def spawn_explore_at(env_step: int, cfg: TrainConfig) -> float:
    """SECA-2 spawn-head exploration floor eta (mixture with Uniform)."""
    a = cfg.algo
    if env_step < a.spawn_warmup_env_steps:
        return a.spawn_explore_max
    frac = min(1.0, (env_step - a.spawn_warmup_env_steps)
               / max(1, a.spawn_explore_decay_env_steps))
    return a.spawn_explore_max + frac * (a.spawn_explore_min - a.spawn_explore_max)


def _mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def _num(value) -> Optional[float]:
    """Pass finite floats through; turn NaN/inf into None (orx drops None)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _stderr(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    return float(np.std(xs, ddof=1) / math.sqrt(len(xs)))


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(agent: VDNAgent, env: FluidVecEnv, n_episodes: int) -> Dict[str, float]:
    """Run greedy episodes on an eval env (population_explore=False)."""
    obs, mask = env.reset()
    b = env.n_envs
    max_steps = env.env.max_steps

    ep_spawn = np.zeros(b, dtype=np.float64)
    ep_caught = np.zeros(b, dtype=np.float64)
    returns: List[float] = []
    lengths: List[float] = []
    spawns: List[float] = []
    finals: List[float] = []
    captures: List[float] = []
    successes: List[float] = []

    max_iters = int(math.ceil(n_episodes / b) * max_steps + max_steps + 10)
    for _ in range(max_iters):
        actions = agent.select_actions(obs, mask, 0.0, 0.0, evaluate=True)
        obs, mask, _rew, done, info = env.step(actions)

        ep_spawn += info["new_agent_mask"].sum(axis=1)
        ep_caught += info["caught_prey"]

        for i in range(b):
            if done[i] > 0.5:
                returns.append(float(info["returned_episode_returns"][i]))
                lengths.append(float(info["returned_episode_lengths"][i]))
                spawns.append(float(ep_spawn[i]))
                finals.append(float(info["active_agents"][i]))
                captures.append(float(ep_caught[i]))
                successes.append(
                    1.0 if float(info["prey_alive"][i].sum()) == 0.0 else 0.0)
                ep_spawn[i] = 0.0
                ep_caught[i] = 0.0
        if len(returns) >= n_episodes:
            break

    return {
        "return_mean": _mean(returns),
        "return_se": _stderr(returns),
        "length_mean": _mean(lengths),
        "spawn_mean": _mean(spawns),
        "final_agents_mean": _mean(finals),
        "captures_mean": _mean(captures),
        "success_rate": _mean(successes),
        "n_episodes": float(len(returns)),
    }


# --------------------------------------------------------------------------- #
# Main training
# --------------------------------------------------------------------------- #
def train(cfg: TrainConfig) -> Dict[str, float]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    os.makedirs("checkpoints", exist_ok=True)

    train_env = FluidVecEnv(cfg.env, population_explore=True, seed=cfg.seed)
    # Reused raw env for the deterministic fixed-seed evaluation bank.
    eval_env = build_predator_prey(cfg.env)

    agent = VDNAgent(train_env.obs_dim, train_env.act_dim, cfg.algo, device)
    buffer = ReplayBuffer(
        cfg.algo.buffer_size, train_env.max_agents, train_env.obs_dim,
        seed=cfg.seed)

    # SECA-2: separate spawn head + centralized team critic (own optimizers).
    controller = (
        SpawnController(train_env.obs_dim, cfg.algo, device)
        if (cfg.algo.spawn_head and cfg.algo.allow_spawn) else None
    )

    def _save_checkpoint(name: str) -> None:
        extra = ({"spawn_head": controller.state_dict()}
                 if controller is not None else None)
        agent.save(os.path.join("checkpoints", name), extra=extra)

    # ---- output files ---------------------------------------------------- #
    metrics_path = "metrics.jsonl"
    events_path = "spawn_events.csv"
    metrics_fh = open(metrics_path, "w", newline="")
    events_fh = open(events_path, "w", newline="")
    event_writer = csv.writer(events_fh)
    event_writer.writerow([
        "env_step", "vec_iter", "env_id", "parent_slot", "child_slot",
        "child_type", "active_after"])

    # ---- orx plan / progress -------------------------------------------- #
    final_n_episodes = cfg.eval_bank_size
    orx.plan([
        {"phase": "train", "of": cfg.total_env_steps, "unit": "env_steps"},
        {"phase": "final_eval", "of": final_n_episodes, "unit": "episodes"},
    ])
    run = orx.progress(total=cfg.total_env_steps, unit="env_steps", phase="train")

    # ---- state ----------------------------------------------------------- #
    obs, mask = train_env.reset()
    b = train_env.n_envs
    m = train_env.max_agents
    ep_spawn = np.zeros(b, dtype=np.float64)
    ep_caught = np.zeros(b, dtype=np.float64)

    # Windowed episode accumulators (reset every log interval).
    win_returns: List[float] = []
    win_lengths: List[float] = []
    win_spawns: List[float] = []
    win_finals: List[float] = []
    win_captures: List[float] = []
    win_success: List[float] = []
    all_returns: List[float] = []

    loss_sum = 0.0
    q_sum = 0.0
    rew_sum = 0.0
    upd_count = 0
    ctrl_sums: Dict[str, float] = {}
    ctrl_count = 0

    env_step = 0
    vec_iter = 0
    last_log_step = 0
    last_eval_step = 0
    last_ckpt_step = 0
    last_eval: Dict[str, float] = {}
    best_eval_return = float("-inf")
    best_eval_step = 0

    print(f"[fluid-rl] start: obs_dim={train_env.obs_dim} "
          f"act_dim={train_env.act_dim} max_agents={m} n_envs={b} "
          f"total_env_steps={cfg.total_env_steps} device={device} "
          f"spawn_head={controller is not None}", flush=True)

    while env_step < cfg.total_env_steps:
        eps = epsilon_at(env_step, cfg)
        eps_spawn = spawn_epsilon_at(env_step, cfg)
        current_lr = learning_rate_at(env_step, cfg)
        agent.set_learning_rate(current_lr)
        if controller is not None:
            spawn_explore = spawn_explore_at(env_step, cfg)
            spawn_g = controller.act(
                obs, mask, spawn_explore=spawn_explore)
            actions = agent.select_actions(
                obs, mask, eps, eps_spawn, spawn_override=spawn_g)
        else:
            actions = agent.select_actions(obs, mask, eps, eps_spawn)
        next_obs, next_mask, rewards, dones, info = train_env.step(actions)

        if controller is not None:
            ctrl_metrics = controller.update(
                rewards, next_obs, next_mask, dones,
                train_actor=(env_step >= cfg.algo.spawn_warmup_env_steps))
            for k, v in ctrl_metrics.items():
                ctrl_sums[k] = ctrl_sums.get(k, 0.0) + v
            ctrl_count += 1

        # --- spawn event log + per-episode accumulators ------------------ #
        new_mask = info["new_agent_mask"]
        spawn_parent = info["spawn_parent"]
        child_type = info["child_type"]
        active_after = info["active_agents"]
        for env_i in range(b):
            for slot in range(m):
                if new_mask[env_i, slot] > 0.5:
                    event_writer.writerow([
                        env_step + b, vec_iter, env_i,
                        int(spawn_parent[env_i, slot]), slot,
                        int(child_type[env_i, slot]),
                        float(active_after[env_i])])
        ep_spawn += new_mask.sum(axis=1)
        ep_caught += info["caught_prey"]

        # Fair-shaping control: when the separate spawn head is off, the
        # committed oracle population potential is applied directly to the
        # flat VDN team reward (same Phi and gamma as SECA-2's TeamCritic).
        # Evaluation and episode-return logging still use the true env reward.
        if controller is None and cfg.algo.spawn_potential:
            rewards_for_learn = shaped_agent_rewards(
                torch.as_tensor(rewards, dtype=torch.float32),
                torch.as_tensor(mask, dtype=torch.float32),
                torch.as_tensor(next_mask, dtype=torch.float32),
                torch.as_tensor(dones, dtype=torch.float32),
                cfg.algo.spawn_potential, cfg.algo.gamma,
            ).numpy()
        else:
            rewards_for_learn = rewards
        buffer.add_batch(
            obs, mask, actions, rewards_for_learn, next_obs, next_mask, dones)

        # --- completed episodes (auto-reset already happened in env) ----- #
        for env_i in range(b):
            if dones[env_i] > 0.5:
                ret = float(info["returned_episode_returns"][env_i])
                length = float(info["returned_episode_lengths"][env_i])
                spawns = float(ep_spawn[env_i])
                final_n = float(info["active_agents"][env_i])
                caught = float(ep_caught[env_i])
                success = 1.0 if float(info["prey_alive"][env_i].sum()) == 0.0 else 0.0
                win_returns.append(ret)
                win_lengths.append(length)
                win_spawns.append(spawns)
                win_finals.append(final_n)
                win_captures.append(caught)
                win_success.append(success)
                all_returns.append(ret)
                ep_spawn[env_i] = 0.0
                ep_caught[env_i] = 0.0

        obs, mask = next_obs, next_mask
        env_step += b
        vec_iter += 1

        # --- learning updates -------------------------------------------- #
        if len(buffer) >= cfg.algo.batch_size and env_step >= cfg.algo.learning_starts:
            for _ in range(cfg.algo.updates_per_iter):
                batch = buffer.sample(cfg.algo.batch_size, device)
                metrics = agent.train_step(batch)
                loss_sum += metrics["loss"]
                q_sum += metrics["q_tot"]
                rew_sum += metrics["reward_tot"]
                upd_count += 1

        # --- periodic logging -------------------------------------------- #
        if env_step - last_log_step >= cfg.log_interval_env_steps or \
                env_step >= cfg.total_env_steps:
            n_ep = len(win_returns)
            record = {
                "env_step": env_step,
                "vec_iter": vec_iter,
                "epsilon": eps,
                "eps_spawn": eps_spawn,
                "buffer_size": len(buffer),
                "train/loss": loss_sum / max(1, upd_count),
                "train/q_tot": q_sum / max(1, upd_count),
                "train/reward_tot": rew_sum / max(1, upd_count),
                "train/lr": current_lr,
                "episodes_in_window": n_ep,
                "episode/return_mean": _mean(win_returns),
                "episode/return_se": _stderr(win_returns),
                "episode/length_mean": _mean(win_lengths),
                "episode/spawn_mean": _mean(win_spawns),
                "episode/final_agents_mean": _mean(win_finals),
                "episode/captures_mean": _mean(win_captures),
                "episode/success_rate": _mean(win_success),
                "episode/return_all_mean": _mean(all_returns[-200:]),
            }
            if ctrl_count > 0:
                for k, v in ctrl_sums.items():
                    record[k] = v / ctrl_count
            record.update({f"eval/{k}": v for k, v in last_eval.items()})
            metrics_fh.write(json.dumps(record) + "\n")
            metrics_fh.flush()
            events_fh.flush()

            orx_metrics = {
                "return": _num(record["episode/return_mean"]),
                "return200": _num(record["episode/return_all_mean"]),
                "spawns": _num(record["episode/spawn_mean"]),
                "agents": _num(record["episode/final_agents_mean"]),
                "success": _num(record["episode/success_rate"]),
                "loss": _num(record["train/loss"]),
                "eps": _num(eps),
            }
            if ctrl_count > 0:
                orx_metrics["spawn_p"] = _num(
                    record.get("spawn_head/p_spawn"))
                orx_metrics["spawn_adv"] = _num(
                    record.get("spawn_head/adv"))
                orx_metrics["spawn_adv_events"] = _num(
                    record.get("spawn_head/adv_spawn"))
                orx_metrics["spawn_critic_loss"] = _num(
                    record.get("spawn_head/critic_loss"))
            if last_eval:
                orx_metrics.update({
                    "eval_return": _num(last_eval.get("return_mean")),
                    "eval_spawns": _num(last_eval.get("spawn_mean")),
                    "eval_agents": _num(last_eval.get("final_agents_mean")),
                    "eval_success": _num(last_eval.get("success_rate")),
                    "eval_captures": _num(last_eval.get("captures_mean")),
                })
            run.step(env_step, **orx_metrics)

            print(
                f"step {env_step:>7d} | eps {eps:.2f}/{eps_spawn:.3f} | "
                f"loss {record['train/loss']:.3f} | "
                f"ep_ret {record['episode/return_mean']:.2f} "
                f"(n={n_ep}) spawn {record['episode/spawn_mean']:.2f} "
                f"agents {record['episode/final_agents_mean']:.1f} "
                f"succ {record['episode/success_rate']:.2f}"
                + (f" | EVAL ret {last_eval.get('return_mean', float('nan')):.2f} "
                   f"spawn {last_eval.get('spawn_mean', float('nan')):.2f} "
                   f"succ {last_eval.get('success_rate', float('nan')):.2f}"
                   if last_eval else ""),
                flush=True)

            # reset window accumulators
            win_returns.clear(); win_lengths.clear(); win_spawns.clear()
            win_finals.clear(); win_captures.clear(); win_success.clear()
            loss_sum = q_sum = rew_sum = 0.0
            upd_count = 0
            ctrl_sums.clear(); ctrl_count = 0
            last_log_step = env_step

        # --- periodic evaluation ----------------------------------------- #
        if env_step - last_eval_step >= cfg.eval_interval_env_steps:
            last_eval = evaluate_fixed_bank(
                agent, cfg.env, cfg.eval_bank_size,
                seed_base=cfg.eval_bank_seed, env=eval_env,
                controller=controller)
            print(f"[eval @ {env_step}] " + " ".join(
                f"{k}={v:.3f}" for k, v in last_eval.items()
                if k != "n_episodes"), flush=True)
            run.step(env_step,
                     eval_return=_num(last_eval.get("return_mean")),
                     eval_spawns=_num(last_eval.get("spawn_mean")),
                     eval_agents=_num(last_eval.get("final_agents_mean")),
                     eval_success=_num(last_eval.get("success_rate")),
                     eval_captures=_num(last_eval.get("captures_mean")))
            # Retain the best dev-bank checkpoint (review #2: the best
            # checkpoint is often not the final one).
            cur_eval_ret = float(last_eval.get("return_mean", float("nan")))
            if math.isfinite(cur_eval_ret) and cur_eval_ret > best_eval_return:
                best_eval_return = cur_eval_ret
                best_eval_step = env_step
                _save_checkpoint("best.pt")
            last_eval_step = env_step

        # --- checkpoint --------------------------------------------------- #
        if env_step - last_ckpt_step >= cfg.checkpoint_interval_env_steps:
            _save_checkpoint(f"ckpt_{env_step}.pt")
            _save_checkpoint("latest.pt")
            last_ckpt_step = env_step

    # ---- final evaluation + summary ------------------------------------ #
    final_eval = evaluate_fixed_bank(
        agent, cfg.env, cfg.eval_bank_size,
        seed_base=cfg.eval_bank_seed, env=eval_env, controller=controller)
    run.phase("final_eval", total=int(final_eval["n_episodes"]), unit="episodes")
    run.step(cfg.total_env_steps, **{
        f"final_{k}": v for k, v in final_eval.items()
        if isinstance(v, float) and math.isfinite(v)})
    try:
        run.row("final_eval",
                return_mean=round(final_eval["return_mean"], 4),
                spawn_mean=round(final_eval["spawn_mean"], 4),
                final_agents=round(final_eval["final_agents_mean"], 3),
                success_rate=round(final_eval["success_rate"], 4))
    except Exception:
        pass

    _save_checkpoint("final.pt")
    summary = {
        "config": json.loads(json.dumps(cfg, default=lambda o: getattr(o, "__dict__", str(o)))),
        "final_eval": final_eval,
        "best_eval": {"return_mean": best_eval_return,
                      "env_step": best_eval_step},
        "n_completed_episodes": len(all_returns),
        "mean_return_all": _mean(all_returns),
    }
    with open("metrics_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)

    metrics_fh.close()
    events_fh.close()
    print("[fluid-rl] done. final eval:",
          {k: round(v, 3) for k, v in final_eval.items()}, flush=True)
    return final_eval
