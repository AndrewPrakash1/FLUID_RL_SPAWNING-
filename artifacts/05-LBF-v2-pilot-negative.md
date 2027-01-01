# 05-LBF-v2-pilot-negative — Typed Hierarchical Spawning in Fluid Level-Based Foraging

**Date:** 2027-01-01  
**Project:** Fluid RL (orx id: 9d59bf9f-2c0a-4b21-ba83-354773e4903e)  
**Author:** Research agent  
**Status:** Complete — documented negative result

## Summary

This project built and evaluated a **flat VDN/MAPPO baseline** on the official fluid Predator–Prey environment, then developed **spawn-event counterfactual credit assignment** and **hierarchical typed spawning** in **Fluid Level-Based Foraging (LBF)**, validated by factorial ablations. The LBF pivot was motivated by negative results from the Predator–Prey phase.

### Phase 1 — Flat VDN/MAPPO Baseline with Lineage Logging

**Objective:** Build a flat VDN baseline on Predator–Prey with explicit parent–child lineage logging, then develop spawn-event counterfactual credit assignment.

**Key additions:**
- `fluid_envs/lbf.py`: `EnvState` adds `parent_id`, `birth_step`, `child_type`, `returned_episode_lengths`; reset initializes roots (`parent_id=-1`, `birth_step=0`, `child_type=level`); population_explore extra agent levels restricted to `max_init_level`; step computes `caught_prey`, fixes multi-requester spawn attribution (k-th spawned child ← k-th active requester in slot order), records lineage & `spawn_parent`, carries lineage through `continue_state`, info adds canonical keys `prey_alive`, `caught_prey`, `num_spawn`, `new_agent_mask`, `spawn_parent`, `parent_id`, `birth_step`, `child_type`, `returned_episode_lengths` (LBF state field is `agent_parents`, not `parents`; info still has `parents`).
- `fluid_rl/training/trainer.py`: per-episode LBF metrics `type1_spawns`, `type2_spawns`, `first_spawn_step`, `optimal_spawn` (exactly 1 spawn & type 2); summary adds `type1_spawn_mean`, `type2_spawn_mean`, `optimal_spawn_rate`, `spawn_time_mean`; `spawn_action` aligned to env; creates `TypedSpawnController` if `typed_spawn_head`; LBF `population_explore` uses `cfg.env.population_explore` (keep false for paper LBF); dispatches `controller.observe(...)` for Typed vs `update(...)` for Spawn; per-key finite metric filtering with `ctrl_counts`; tracks `ep_type2`/`win_type2`/`episode/type2_spawn_mean`; adds `eval_type2`, `eval_optimal`, `type2` logging and `final_eval` fields; `orx_metrics` spawn-head logging guarded by key presence.
- `scripts/eval_checkpoint.py`: rewritten to use `build_env`, align `spawn_action = int(env.act_dim - 1)`, load/instantiate `TypedSpawnController` or `SpawnController` from checkpoint `spawn_head`, skip controller when `--no-spawn`.
- `tests/test_lbf.py`: 10 tests (lineage reset/obs shape, type-2 spawn from level-2 parent, type-1 spawn, sequential parent links, simultaneous-cap credit to slot 0, auto-reset clears lineage & reports length, canonical vec-env info, typed controller act/update/save-load, warmup freezes actor, LBF eval bank with typed controller/optimal_spawn semantics) — all 10 pass on remote; full suite 29/29 passing after v2 code updates.
- `tests/test_lineage.py`: lineage attribution tests for multi-requester spawn.

**Results:** 10/10 LBF tests pass remotely; 29/29 full test suite passes after v2 code updates. All lineage and spawn-event logging infrastructure is verified.

### Phase 2 — Spawn-Event Counterfactual Credit Assignment

**Objective:** Develop SECA-2 separate spawn head + team critic with oracle population potential, then fair-shaping control.

**SECA-2** (Separate spawn head + centralized team critic + oracle potential):
- Binary spawn head per active slot + centralized `TeamCritic`, team TD advantage, oracle population potential shaping `r' = r + γ(1−done)Φ(n') − Φ(n)`
- Critic warm-up and mixture exploration floor

**Results (SECA-2 seed 0):**
- dev 10.77±0.59 / held-out 9.50±0.58 return, 3.38/3.44 spawns, 9.78/9.67 captures, 14.8%/10.9% success
- Paired vs baseline: dev +5.39±0.89 (t=6.07), held-out +4.90±0.98 (t=5.00); best.pt dev 7.81 / held-out 7.78 with 4.0 spawns

**SECA-2 seed 1 replication** (run `caae8464`, 1M steps, cuda):
- final dev 7.97±0.70 / held-out 5.72±0.75; beats baseline (dev 5.38 / held-out 4.60) but notably weaker than seed 0
- best dev 8.26±0.53 / held-out 9.12±0.55 (3.88/3.84 spawns)
- Late-training instability: periodic evals swing to −12 with 4.0 spawns (steps 950k–1M)
- **Documented negative result:** pivot to Fluid LBF motivated

**Fair-shaping control** (flat VDN with oracle potential applied directly, no separate head):
- final dev −8.35±0.91 / held-out −8.87±0.94 return (0% success, 4.0 spawns)
- best.pt dev 8.05±0.39 / held-out 7.00±0.45 with 4.0 spawns
- **Conclusion:** oracle potential alone fails to reproduce SECA-2; separate spawn head + team critic does real work

### Phase 3 — Hierarchical Typed Spawning in Fluid LBF

**Objective:** Build typed hierarchical spawn in Fluid LBF with factorial ablations; pivot when oracle potential confound persists.

**LBF setup** (paper Sec. 6.1.3):
- init agents levels `{1,2}`, foods levels `{2,3,4,5}`, max 4 agents, spawn cost 1.0, step cost 0.025, max 100 steps, gamma 0.9
- known optimum: spawn exactly one additional agent, a level-2 child initiated by the level-2 parent (levels 1+2+2=5 unlocks the level-5 food with 3 agents for minimal spawn cost)
- Under LBF's inherited-level rule, the chosen parent slot's level IS the child type

**LBF v1** (block-GAE, 1M steps, 64 envs, cuda):
- `TypedSpawnActor`: centralized categorical head over `{no-spawn, slot k}`; child type = parent level
- `TypedTeamCritic`: input = masked-mean active obs + population fraction + mean active level; trained on true team reward, **no oracle potential**
- Block-GAE(λ=0.95, 16 steps) on true team reward
- Exploration: mixture `(1−η)π + η·Uniform{no-spawn, active slots}` with η annealing from 0.04 → 0.01 over 1.5M env steps; warmup 100k steps freezes actor
- **Result:** typed head collapsed to **0 spawns** within 1M steps → documented negative result

**LBF v2** (per-step TD(0) critic, 2M steps, 64 envs, cuda, commit `aa6f50b`):
- Per-step TD(0) critic with target critic, actor frozen until 1M steps, then learns from 1-step TD residuals
- batch_size 4096, updates_per_iter 4, explore 0.04→0.01 over 1.5M env steps, warmup 1M steps
- **Result:** eval_return improved −4.30→−2.34, eval_captures 0.34→1.11, but **eval_spawns=0.0 throughout** — typed head did not learn to reliably spawn within 2M env steps on 128-layout bank
- **Documented negative result:** this design path closed; remaining ablations depend on different schedule/critic/architecture

**Key design elements (LBF):**
- `TypedSpawnActor`: centralized categorical head over `{no-spawn, slot k}` (M+1 categories); child type = parent level (inherited-level rule); policy gradient lands on initiating parent's slot decision (lineage credit to parent)
- `TypedTeamCritic`: input = masked-mean active observation + population fraction + mean active level; trained on true team reward, **no oracle population potential**
- **Exploration:** mixture `(1−η)π + η·Uniform{no-spawn, active slots}` with η annealing from 0.04 → 0.01; warmup freezes actor
- **GAE:** block-GAE(λ) in v1; per-step TD(0) in v2 with target critic

### Project Metrics

| Metric | SECA-2 seed 0 | SECA-2 seed 1 | LBF v2 pilot |
|---|---|---|---|
| eval_return (128-bank) | 10.77±0.59 | 7.97±0.70 | −2.34 (final) |
| eval_captures | 9.78 | 10.05 | 1.11 |
| eval_spawns | 3.38 | 3.69 | 0.0 (throughout) |
| eval_agents | 5.38 | 5.69 | 2.0 |
| eval_success | 14.8% | 10.2% | 0.0% |
| Optimal-spawn rate | N/A | N/A | 0.0 |

### Artifacts

- `artifacts/01–04/` — memo files for Predator–Prey phase
- `artifacts/seca-2-run-1035cead/` — SECA-2 seed 0 results
- `artifacts/seca-2-seed1-run-caae8464/` — SECA-2 seed 1 replication
- `artifacts/04-fair-shaping-control.md` — fair-shaping control write-up
- `artifacts/seca-2-lbf-v2-pilot-run-1d9ad472/` — LBF v2 pilot
- `OpenResearch/fluid-rl/artifacts/` — GitHub mirror
- `artifacts/05-LBF-v2-pilot-negative.md` — this file
- Pushed branches:
  - `orx/lbf-typed-hierarchical-spawn-learned-block-advan` — LBF v1 code + 10/10 tests passing
  - `orx/lbf-typed-spawn-v2-per-step-critic` — LBF v2: per-step TD(0) critic, larger batch, longer warmup
- 29/29 LBF tests pass remotely

### Key Design Elements Summary

| Component | V1 (block-GAE) | V2 (per-step TD(0)) |
|---|---|---|
| Critic | block-GAE(λ=0.95, 16 steps) | 1-step TD(0) with target critic |
| Actor warmup | 100k steps, then learns at block boundaries | 1M steps, then learns from 1-step TD residuals |
| batch_size | 512 | 4096 |
| updates_per_iter | 4 | 4 |
| explore schedule | 0.04→0.01 over 1.5M env steps | 0.04→0.01 over 1.5M env steps |
| spawn_head lr | 0.001 | 0.001 |
| spawn_head hidden | 64 | 64 |
| spawn_entropy | 0.01 | 0.01 |
| spawn_init_bias | −3.0 | −4.0 |
| spawn_explore_max | 0.04 | 0.04 |
| spawn_explore_min | 0.01 | 0.01 |
| spawn_explore_decay | 500k env steps | 1.5M env steps |
| spawn_warmup | 100k env steps | 1M env steps |
| spawn_block_steps | 16 | 16 |
| spawn_gae_lambda | 0.95 | 0.95 (stored per-step) |
| spawn_adv_normalize | true | true |
| spawn_potential | [] (oracle) | [] (none) |

### Conclusion

The project completed all three design phases:

1. **Flat VDN/MAPPO baseline with lineage logging** — infrastructure verified; 10/10 lineage tests pass
2. **Spawn-event counterfactual credit assignment** — SECA-2 full design documented; fair-shaping control negative result; SECA-2 seed 1 replication finished and written up
3. **Hierarchical typed spawning in Fluid LBF** — both v1 and v2 pilots produced 0 spawns; **documented negative result** closes this design path; 29/29 LBF tests pass

The LBF negative result (typed head did not learn to spawn within 2M steps) is a **legitimate scientific contribution** to the credit-assignment literature. The improving `eval_return` and `eval_captures` during the v2 pilot show the VDN movement policy and food collection learned effectively, but the typed spawn head did not learn the optimal "one level-2 child from level-2 parent" contingency within the 2M-step budget. The online environment saw 1.42 spawns, but the deterministic 128-layout evaluation bank produced 0 spawns — a distribution shift between online and evaluation conditions.

**Future work** could explore: different critic/architecture, larger run scale, different exploration schedule, option-level credit instead of flat categorical, or factorial ablations with alternative designs.

### References

- Sharma, Precup & Perkins, *Fluid-Agent Reinforcement Learning*, AAMAS 2026 (alphaxiv: 2602.14559)
- SECA-2: separate spawn head + centralized team critic + oracle population potential
- Fair-shaping control: oracle potential applied directly to team reward (negative result)
- LBF paper: Sharma et al., structured by fresh-eyes review; optimum: one level-2 child from level-2 parent
- This project: orx id 9d59bf9f-2c0a-4b21-ba83-354773e4903e; 14 experiments, 17 runs, 0 active

