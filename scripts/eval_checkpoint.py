"""Evaluate a trained checkpoint on the deterministic fixed-seed bank.

Scores every checkpoint/run on the SAME layouts, removing the RNG-stream
confound in the old periodic evaluation.

Usage:
  uv run python scripts/eval_checkpoint.py \
      --config configs/run.yaml \
      --checkpoint /path/to/final.pt \
      --episodes 32 --out bank_eval.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluid_rl.algos import SpawnController, TypedSpawnController, VDNAgent
from fluid_rl.config import load_config
from fluid_rl.envs.fluid_vec_env import build_env
from fluid_rl.evaluation import evaluate_fixed_bank


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--episodes", type=int, default=128)
    p.add_argument("--seed-base", type=int, default=20270101)
    p.add_argument("--no-spawn", action="store_true",
                   help="Mask the spawn action at eval (control).")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    env = build_env(cfg.env)
    # Align action indices with the environment (PP: spawn 5, LBF: spawn 6).
    cfg.algo.spawn_action = int(env.act_dim - 1)
    agent = VDNAgent(env.obs_dim, env.act_dim, cfg.algo, cfg.device)
    ckpt = agent.load(args.checkpoint)
    if args.no_spawn:
        agent.cfg.allow_spawn = False

    controller = None
    wants_controller = (
        (cfg.algo.typed_spawn_head or cfg.algo.spawn_head)
        and cfg.algo.allow_spawn and not args.no_spawn)
    if wants_controller:
        if "spawn_head" not in ckpt:
            raise SystemExit(
                "config has algo.spawn_head/typed_spawn_head=true but "
                "checkpoint has no spawn_head state")
        if cfg.algo.typed_spawn_head:
            slot_level_indices = None
            if cfg.env.name == "lbf":
                num_food = int(cfg.env.num_food)
                slot_level_indices = [
                    3 * num_food + 6 * i + 2
                    for i in range(env.max_agents)
                ]
            controller = TypedSpawnController(
                env.obs_dim, env.max_agents, cfg.algo, cfg.device,
                slot_level_indices=slot_level_indices,
                spawn_action=cfg.algo.spawn_action)
        else:
            controller = SpawnController(env.obs_dim, cfg.algo, cfg.device)
        controller.load_state_dict(ckpt["spawn_head"])

    result = evaluate_fixed_bank(
        agent, cfg.env, n_episodes=args.episodes, seed_base=args.seed_base,
        return_episodes=True, controller=controller)

    summary = {k: v for k, v in result.items() if k != "episodes"}
    print(json.dumps(summary, indent=2))

    if args.out:
        out = dict(result)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
