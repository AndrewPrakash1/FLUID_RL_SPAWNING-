# Fluid RL — Hierarchical Credit Assignment for Spawning Heterogeneous Agents

Research code for **when and what agents spawn, and how to assign credit across
the parent→child boundary** in fluid-agent MARL (variable populations where
agents create new agents). Built on the environments of
[*Fluid-Agent Reinforcement Learning* (Sharma, Precup & Perkins, AAMAS 2026)](https://www.alphaxiv.org/abs/2602.14559).

> **Status (2026-12-31):** baseline stage. The official JAX environments are
> vendored and extended with explicit lineage; a flat parameter-shared **VDN**
> baseline on reduced-scale Fluid Predator-Prey runs end to end locally.
> Credit-assignment, hierarchy and typed agents are the next experiment rounds.

## Stack

- **Environments:** official [`fluid-envs`](https://github.com/shishir13sharma/fluid-envs)
  (JAX), vendored under [`fluid_envs/`](fluid_envs/) at upstream commit
  `6f0ac76` (MIT, see [`LICENSES/`](LICENSES/)). We do **not** reimplement the
  grid dynamics.
- **Trainers:** PyTorch. The JAX env is vectorized with `jax.vmap` and wrapped
  by [`FluidVecEnv`](fluid_rl/envs/fluid_vec_env.py), which crosses the
  framework boundary with numpy arrays.
- **Runs:** the fixed command `bash scripts/orx_run.sh` (uv sync →
  `python -m fluid_rl.scripts.train --config configs/run.yaml`). Experiment
  branches change committed config/code, never the command.

## Layout

```
fluid_envs/                 # vendored upstream JAX envs + our lineage extension
fluid_rl/
  config.py                 # YAML config dataclasses
  envs/fluid_vec_env.py     # batched numpy-facing wrapper
  models/q_networks.py      # parameter-shared (dueling) Q network
  algos/buffers.py          # padded-slot replay buffer
  algos/vdn.py              # flat VDN + spawn-aware epsilon exploration
  training/trainer.py       # collection, updates, eval, CSV/JSONL + orx signals
  scripts/train.py          # entry point
configs/run.yaml            # fixed config used by the run command
configs/smoke.yaml          # fast integration check (not an experiment)
tests/                      # lineage, wrapper, buffer tests (9)
orx/                        # saved run view (signals/charts) and stage plan
orx_run.py                  # vendored stdlib-only orx progress helper
```

## Quick start

```bash
uv sync
uv run pytest -q                                   # 9 tests
uv run python -m fluid_rl.scripts.train \
    --config configs/smoke.yaml                    # ~1 min end-to-end check
bash scripts/orx_run.sh                            # the tracked baseline run
```

A run writes, in its working directory:

- `metrics.jsonl` — one record per log interval (train + eval metrics),
- `spawn_events.csv` — every successful spawn:
  `env_step, vec_iter, env_id, parent_slot, child_slot, child_type, active_after`,
- `metrics_summary.json` — final greedy evaluation + resolved config,
- `checkpoints/` — `latest.pt`, periodic and `final.pt`.

## Two things that are easy to get wrong

1. **Predator-Prey cost signs.** In the upstream PP environment, `step_cost`
   and `spawn_cost` are *added directly* to the reward vector, so penalties are
   **negative**: the paper's $c_{\text{spawn}}=10$ is `spawn_cost=-10.0` and
   $c_{\text{step}}=0.01$ is `step_cost=-0.01`. (LBF/PuddleBridge negate
   internally and take positive costs.) The upstream random rollout uses
   `-10.0` / `-0.01`.
2. **Joint reward accounting.** PP's per-agent reward vector sums to the
   team's joint return (capture/penalty terms are broadcast, costs are
   per-capita). VDN therefore sums per-agent Q values and per-agent rewards
   over **active slots only**, with inactive slots masked in the buffer,
   targets and action selection.

## Lineage extension

Upstream `EnvState.parents` is only a per-slot *count* of children spawned.
Our fork adds, for Predator-Prey:

- `parent_id[slot]` — parent slot of each agent (`-1` for initial roots),
- `birth_step[slot]` — activation step,
- `child_type[slot]` — discrete type id (all `0` until typed agents land),
- per-step `info` fields `spawn_parent`, `new_agent_mask`, `num_spawn`,
  `parent_id`, `birth_step`, `child_type`.

Child slots are the next inactive slots in ID order, and the first successful
requesters in ID order become parents (matching upstream spawn assignment).
Tests in [`tests/test_lineage.py`](tests/test_lineage.py) pin this behavior,
including the population cap and auto-reset clearing lineage.

## Roadmap (experiment rounds)

1. **Baseline (this branch):** flat VDN + lineage on reduced PP, SIP.
2. Flat algorithm/cost sanity: MAPPO and spawn-cost sweep (SIP/SCP).
3. **Spawn-event counterfactual credit** (core novelty): COMA-style
   counterfactual spawn advantage + lineage attribution, validated against
   branched-rollout counterfactuals.
4. **Hierarchy:** temporally extended parent roles/options; hierarchy-only vs
   credit-only vs full factorial ablations.
5. **Types:** explicit Scout/Worker/Runner types; typed LBF then a new
   role-complement environment with an oracle spawn schedule.
6. Optional agent death; scale-up and cloud runs.

See the project artifacts memo `01-orientation-and-research-plan.md` for the
full paper findings, exact hyperparameters, novelty scan (TOCA positioning),
and experiment tree.
