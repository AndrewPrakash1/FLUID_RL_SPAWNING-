"""Paired spawn-budget intervention sweep on the deterministic eval bank.

For each budget B (max number of SPAWN actions allowed per episode), run the
same fixed bank of layouts and, whenever the greedy policy asks to spawn
beyond B, substitute that slot's best *non-spawn* action. Because every budget
uses identical reset/step keys, per-episode returns are paired across B.

This estimates the causal value of successive spawns at test time and reveals
the interior population optimum the unconstrained policy overshoots.

Usage:
  uv run python scripts/budget_sweep.py \
    --config /tmp/pp12_cap6.yaml --checkpoint <final.pt> \
    --episodes 128 --budgets 0,1,2,3,4 \
    --out artifacts/spawn-advantage-validation/budget_sweep_128_final.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
import numpy as np
import torch

from fluid_rl.algos import VDNAgent
from fluid_rl.config import load_config
from fluid_rl.envs.fluid_vec_env import build_predator_prey

SPAWN = 5
NOOP = 4


def run_budget(agent, env, reset_keys, budget: int, seed_base: int):
    k = reset_keys.shape[0]
    (obs, mask), state = jax.vmap(env.reset, in_axes=(0, None))(
        reset_keys, False)

    active = np.ones(k, dtype=bool)
    spawn_used = np.zeros(k, dtype=np.int64)
    ep_spawn = np.zeros(k)
    ep_caught = np.zeros(k)
    returns = np.full(k, np.nan)
    captures = np.zeros(k)
    spawns = np.zeros(k)
    success = np.zeros(k)

    nonspawn_idx = [a for a in range(env.act_dim) if a != SPAWN]

    for t in range(env.max_steps):
        with torch.no_grad():
            obs_t = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
            q = agent.q(obs_t)
            greedy = q.argmax(dim=-1).cpu().numpy()
            q_ns = q.clone()
            q_ns[..., SPAWN] = -1e9
            best_ns = q_ns.argmax(dim=-1).cpu().numpy()

        actions = greedy.copy()
        mask_np = np.asarray(mask)
        for i in range(k):
            if not active[i]:
                actions[i] = 0
                continue
            for slot in range(env.max_agents):
                if mask_np[i, slot] < 0.5:
                    actions[i, slot] = NOOP
                    continue
                if actions[i, slot] == SPAWN:
                    if spawn_used[i] < budget:
                        spawn_used[i] += 1
                    else:
                        actions[i, slot] = int(best_ns[i, slot])

        step_keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(
            reset_keys, t + 1)
        (obs, mask), state, _r, terminal, info = jax.vmap(env.step)(
            step_keys, state, jnp.asarray(actions))

        ep_spawn += np.asarray(info["new_agent_mask"]).sum(axis=1)
        ep_caught += np.asarray(info["caught_prey"])

        done = np.asarray(terminal[:, 0]) > 0.5
        prey_alive = np.asarray(info["prey_alive"])
        ret = np.asarray(info["returned_episode_returns"])
        for i in range(k):
            if active[i] and done[i]:
                returns[i] = ret[i]
                captures[i] = ep_caught[i]
                spawns[i] = ep_spawn[i]
                success[i] = 1.0 if prey_alive[i].sum() == 0 else 0.0
                active[i] = False
        if not active.any():
            break

    return {
        "returns": returns,
        "captures": captures,
        "spawns": spawns,
        "success": success,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--budgets", default="0,1,2,3,4")
    p.add_argument("--seed-base", type=int, default=20270101)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cfg = load_config(args.config)
    env = build_predator_prey(cfg.env)
    agent = VDNAgent(env.obs_dim, env.act_dim, cfg.algo, cfg.device)
    agent.load(args.checkpoint)
    agent.q.eval()

    budgets = [int(x) for x in args.budgets.split(",")]
    reset_keys = jax.random.split(jax.random.PRNGKey(args.seed_base),
                                  args.episodes)

    results = {}
    for b in budgets:
        out = run_budget(agent, env, reset_keys, b, args.seed_base)
        results[b] = out
        print(f"B={b}: return {np.nanmean(out['returns']):6.2f} "
              f"± {np.nanstd(out['returns'], ddof=1)/np.sqrt(args.episodes):.2f} "
              f"| captures {out['captures'].mean():5.2f} "
              f"| spawns {out['spawns'].mean():.2f} "
              f"| success {out['success'].mean():.3f}", flush=True)

    # Paired marginal return of allowing the b-th spawn.
    marginals = []
    for prev, b in zip(budgets[:-1], budgets[1:]):
        d = results[b]["returns"] - results[prev]["returns"]
        marginals.append({
            "from_budget": prev, "to_budget": b,
            "mean_delta": float(np.nanmean(d)),
            "paired_se": float(np.nanstd(d, ddof=1) / np.sqrt(len(d))),
            "t": float(np.nanmean(d) / (np.nanstd(d, ddof=1) / np.sqrt(len(d)) + 1e-12)),
        })
        m = marginals[-1]
        print(f"  marginal {prev}->{b}: {m['mean_delta']:+.2f} "
              f"± {m['paired_se']:.2f} (t={m['t']:.1f})")

    summary = {
        "checkpoint": args.checkpoint,
        "config": args.config,
        "episodes": args.episodes,
        "seed_base": args.seed_base,
        "budgets": {
            str(b): {
                "return_mean": float(np.nanmean(results[b]["returns"])),
                "return_se": float(np.nanstd(results[b]["returns"], ddof=1)
                                   / np.sqrt(args.episodes)),
                "captures_mean": float(results[b]["captures"].mean()),
                "spawns_mean": float(results[b]["spawns"].mean()),
                "success_rate": float(results[b]["success"].mean()),
            } for b in budgets
        },
        "marginals": marginals,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    csv_path = out_path.with_suffix(".csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["budget", "return_mean", "return_se",
                    "captures_mean", "spawns_mean", "success_rate"])
        for b in budgets:
            s = summary["budgets"][str(b)]
            w.writerow([b, s["return_mean"], s["return_se"],
                        s["captures_mean"], s["spawns_mean"], s["success_rate"]])
    print(f"wrote {out_path} and {csv_path}")


if __name__ == "__main__":
    main()
