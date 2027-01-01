# Fluid RL — Hierarchical Credit Assignment for Spawning Heterogeneous Agents

Research code for **when and what agents spawn, and how to assign credit across
the parent→child boundary** in fluid-agent MARL (variable populations where
agents create new agents). Built on the environments of
[*Fluid-Agent Reinforcement Learning* (Sharma, Precup & Perkins, AAMAS 2026)](https://www.alphaxiv.org/abs/2602.14559).

> **Status (2027-01-01):** pivoting to **typed hierarchical spawning in Fluid
> Level-Based Foraging (LBF)**. The Predator–Prey phase is complete and archived
> in the project artifacts: flat VDN baseline, no-spawn control, budget oracle,
> SECA-2 (separate spawn head + centralized team critic + oracle population
> potential), a fair-shaping control, and a seed-1 replication. SECA-2 seed 0
> reached dev 10.77 / held-out 9.50 return vs baseline 5.38 / 4.60, but the
> effect is seed-unstable (seed 1 final dev 7.97 / held-out 5.72; best 8.26),
> the oracle potential is a confound, and the spawn count never settles at the
> optimal B*=3. The new LBF testbed removes the oracle: the paper's typed-spawn
> LBF scene has a known optimum (spawn exactly one level-2 child from the
> level-2 parent) and we train a **typed spawn/type head with a learned GAE
> block team advantage and lineage credit to the chosen parent**, compared
> against flat VDN with a spawn action and a no-spawn control.

## Stack

- **Environments:** official [`fluid-envs`](https://github.com/shishir13sharma/fluid-envs)
  (JAX), vendored under [`fluid_envs/`](fluid_envs/) at upstream commit
  `6f0ac76` (MIT, see [`LICENSES/`](LICENSES/)). We do **not** reimplement the
  grid dynamics; we add explicit parent→child lineage and canonical info keys
  shared by Predator–Prey and LBF.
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
  config.py                 # YAML config dataclasses (PP + LBF + typed head)
  envs/fluid_vec_env.py     # batched numpy-facing wrapper (build_predator_prey / build_lbf)
  models/q_networks.py      # parameter-shared (dueling) Q network
  algos/buffers.py          # padded-slot replay buffer
  algos/vdn.py              # flat VDN + spawn-aware epsilon exploration
  algos/spawn_head.py       # SECA-2 spawn head/team critic + TypedSpawnController
  evaluation.py             # deterministic fixed-seed evaluation bank
  training/trainer.py       # collection, updates, eval, CSV/JSONL + orx signals
  scripts/train.py          # entry point
scripts/eval_checkpoint.py  # bank evaluation of a checkpoint (dev / held-out)
scripts/budget_sweep.py     # oracle spawn-budget sweep helper
configs/run.yaml            # fixed config used by the run command (per branch)
configs/smoke.yaml          # fast integration check (not an experiment)
tests/                      # lineage, wrapper, buffer, spawn-head, LBF tests (29)
orx/                        # saved run view (signals/charts) and stage plan
orx_run.py                  # vendored stdlib-only orx progress helper
```

## Quick start

```bash
uv sync
uv run pytest -q                                   # 29 tests
uv run python -m fluid_rl.scripts.train \
    --config configs/smoke.yaml                    # ~1 min end-to-end check
bash scripts/orx_run.sh                            # the tracked experiment run
```

A run writes, in its working directory:

- `metrics.jsonl` — one record per log interval (train + eval metrics),
- `spawn_events.csv` — every successful spawn:
  `env_step, vec_iter, env_id, parent_slot, child_slot, child_type, active_after`,
- `metrics_summary.json` — final greedy evaluation + resolved config,
- `checkpoints/` — `latest.pt`, periodic `best.pt` and `final.pt`.

Checkpoint bank evaluation (same layouts for every checkpoint/run):

```bash
uv run python scripts/eval_checkpoint.py \
    --config configs/run.yaml --checkpoint checkpoints/final.pt \
    --episodes 128 --seed-base 20270101 --out eval_final.json
```

Dev bank seed base is `20270101`; held-out is `20270201`.

## Environments and methods

### Fluid Predator–Prey (completed phase)

- **Flat VDN baseline** with SPAWN in the shared per-agent Q (12 prey, max 6
  agents, SIP cost; population explore on).
- **No-spawn control** (`allow_spawn=false`).
- **SECA-2**: separate binary spawn head per active slot + centralized team
  critic (`TeamCritic`), team TD advantage, oracle population potential
  shaping `r' = r + γ(1−done)Φ(n') − Φ(n)`, critic warm-up and mixture
  exploration floor. Seed 0: dev 10.77±0.59 / held-out 9.50±0.58.
- **Fair-shaping control**: flat VDN with the same oracle potential applied
  directly to the team reward (no separate head); fails to reproduce SECA-2.
- **Seed-1 replication**: final dev 7.97±0.70 / held-out 5.72±0.75 (best
  dev 8.26), beating baseline but much weaker than seed 0 and still unstable
  late in training.
- Per-episode eval metrics: return, length, spawns, type1/type2 spawns,
  optimal-spawn rate, first-spawn step, final agents, captures, success.

### Fluid Level-Based Foraging (typed hierarchical spawn)

Paper setup (Sec. 6.1.3): initial agents levels `{1,2}`, food levels
`{2,3,4,5}`, max 4 agents, spawn cost 1.0, step cost 0.025, max 100 steps,
gamma 0.9, fixed two-agent start (`population_explore=false`). The known
optimum is to spawn **exactly one additional agent, a level-2 child initiated
by the level-2 parent** (levels 1+2+2 = 5 unlock the level-5 food with three
agents at minimal spawn cost). Under LBF's inherited-level rule, the chosen
parent slot's level **is** the child type.

Arms (seeds 0–2, fixed 128-layout dev and held-out banks):

1. **Typed hierarchical spawn head** (`typed_spawn_head: true`):
   `TypedSpawnController` chooses one of `{no-spawn, spawn from active slot k}`
   per env step. The slot's level determines child type 1 or 2, so the head
   jointly decides **when** to spawn and **what type / which parent** spawns.
   It is trained on-policy with a learned GAE(λ) block team advantage from a
   centralized `TypedTeamCritic` on the **true team reward** (no oracle
   potential); the gradient lands on the chosen parent's decision (lineage
   credit to the parent). Movement stays with VDN (SPAWN masked out of Q).
2. **Flat VDN with spawn action**: SPAWN is a primitive action in VDN's Q.
3. **No-spawn VDN control**: `allow_spawn=false`; lower bound (only foods
   level 2 and 3 are collectable with levels `{1,2}`).

## Two things that are easy to get wrong

1. **Predator-Prey cost signs.** In the upstream PP environment, `step_cost`
   and `spawn_cost` are *added directly* to the reward vector, so penalties are
   **negative**: the paper's $c_{\text{spawn}}=10$ is `spawn_cost=-10.0` and
   $c_{\text{step}}=0.01$ is `step_cost=-0.01`. LBF instead negates costs
   internally and takes positive `spawn_cost=1.0`, `step_cost=0.025`.
2. **Joint reward accounting.** Both envs' per-agent reward vectors sum to the
   team's joint return. VDN therefore sums per-agent Q values and per-agent
   rewards over **active slots only**, with inactive slots masked in the
   buffer, targets and action selection.

## Lineage extension

Upstream `EnvState.parents` is only a per-slot *count* of children spawned.
Our fork adds, for Predator–Prey and LBF (`EnvState.parent_id`,
`birth_step`, `child_type`, `returned_episode_lengths`):

- `parent_id[slot]` — parent slot of each agent (`-1` for initial roots),
- `birth_step[slot]` — activation step,
- `child_type[slot]` — type id (`0` for PP roots/homogeneous; the agent's level
  in LBF, so spawned children carry their inherited level 1 or 2),
- per-step `info` fields `spawn_parent`, `new_agent_mask`, `num_spawn`,
  `parent_id`, `birth_step`, `child_type`, plus canonical `caught_prey`,
  `prey_alive`, `active_agents`, `returned_episode_returns`,
  `returned_episode_lengths`.

Child slots are the next inactive slots in ID order; the first successful
requesters in ID order become distinct parents (the k-th child gets the k-th
requester). Tests in [`tests/test_lineage.py`](tests/test_lineage.py) and
[`tests/test_lbf.py`](tests/test_lbf.py) pin this behavior, including the
population cap, multiple simultaneous/sequential spawns, and auto-reset
clearing lineage.

## Roadmap (experiment rounds)

1. ~~Flat VDN baseline, controls, budget oracle and SECA-2 on Predator–Prey.~~
2. ~~SECA-2 replication and fair-shaping control (seed-unstable; oracle
   potential confound).~~
3. **Typed hierarchical spawn in LBF** (current): typed spawn/type head with
   learned block team advantage + lineage credit vs flat VDN with spawn vs
   no-spawn control, 3 seeds on fixed dev/held-out banks.
4. Factorial ablations for the paper: spawn credit (lineage vs shared) ×
   hierarchy (option-level vs flat) × block advantage vs TD; optional agent
   death and scale-up.

Earlier Predator–Prey artifacts, reports and run checkpoints are kept in the
project artifacts directory (not in git): `01`–`04` memo files and per-run
folders `baseline-run2-flat-vdn/`, `control-nospawn-12-cap6/`,
`seca-2-run-1035cead/`, `control-flat-vdn-oracle-potential-run-45743735/`,
`seca-2-seed1-run-caae8464/`, etc.
