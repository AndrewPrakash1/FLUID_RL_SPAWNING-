# Fluid RL — Orientation, Verified Findings & Research Plan

*Prepared 2026-12-31 from the project context doc, the AAMAS 2026 Fluid-Agent paper, its official companion code, a live feasibility check on this machine, and an initial novelty scan. This is a working document; update it as experiments answer questions.*

---

## 1. The goal in one paragraph

Build algorithms for **fluid-agent MARL** — environments where agents can create new agents — that learn **when to spawn, what type to spawn, and how to assign credit across the parent→child boundary**. The target is an algorithmic + empirical paper (NeurIPS/ICLR/ICML style) with clean ablations showing that (a) hierarchy and (b) lineage-aware credit assignment and (c) typed specialization each contribute. The original context brief is preserved at [references/original-project-context.md](references/original-project-context.md).

The key reframing after reading the paper and the newest adjacent work: **the open problem is not "can agents learn to spawn" (the paper shows flat VDN/MAPPO can), but credit assignment for *endogenous* population change — a spawn event is itself a chosen action with an identifiable parent, a child type, and delayed consequences.** The closest 2026 competitor explicitly leaves endogenous turnover as future work (§4).

---

## 2. Verified project state (2026-12-31)

- **Git repo** `/Users/andrewbenjamin/OpenResearch/fluid-rl`: one commit `e81a66d "Initialize OpenResearch project"`, no code, no experiment nodes, **no run command set**. This chat's worktree is at detached HEAD on that commit.
- **Paper**: Sharma, Precup & Perkins, *Fluid-Agent Reinforcement Learning*, AAMAS 2026, arXiv [2602.14559](https://www.alphaxiv.org/abs/2602.14559). Full extracted text saved at [references/fluid-agent-paper-fulltext.md](references/fluid-agent-paper-fulltext.md).
- **Official code exists** (the context doc assumed environments would need reimplementation): [github.com/shishir13sharma/fluid-envs](https://github.com/shishir13sharma/fluid-envs), MIT license, last updated 2026-07-10. It contains the **three exact paper environments in JAX** (~2,500 lines) plus contract tests and a random-rollout example. **No training/algorithm code is released**; the paper appendix says experiments used JAX + Flax + Optax + Flashbax.
- **Feasibility check passed on this machine**: with `uv` + Python 3.12, `fluid-envs` installs against JAX 0.12.2 (CPU) and **all 12 contract tests pass** (27 s). A throwaway venv is at the session temp dir (`fluid-refs/fluid-venv`, ~471 MB); uv cache ~583 MB.
- **Machine**: Apple M1 (8-core CPU/GPU class), **8 GB RAM**, disk only **~3–4 GB free** (Data volume reported 98% used). System Python is 3.15 (too new for some ML wheels); use `uv` to pin 3.11/3.12.
- **Compute backends**: only `local` is configured (detached process on this machine; each run gets an isolated snapshot + its own `.venv`; venvs/caches of all but the three newest local runs are reclaimed). No SSH host, no HF/Modal/k8s/Slurm/OpenResearch credentials.

**Implication:** develop and validate at *reduced scale* locally (target minutes-to-tens-of-minutes per run); treat paper-scale vectorization (the paper used 1,024–20,000 parallel envs and curves to ~1e8–5e9 steps) as a later cloud step once a remote backend is connected. Freeing disk space (aim ≥15–20 GB) is advisable before checkpoints and datasets accumulate.

---

## 3. What the paper actually establishes (facts to build on)

### 3.1 Formal setup
- **POFSG** extends POSG with an alive set `L(s)` and a special spawn action; population capped at `N`. Equilibrium existence (stationary mixed NE; finite-horizon SPNE under public actions/perfect recall) is proved by reduction to a fixed-player game where inactive slots take a no-op action.
- All three envs use a **fixed `max_agents` slot array + active mask** implementation — the same padding pattern variable-population MARL code will use.

### 3.2 Environments and exact paper configurations

| Env | Dynamics that matter | Key paper config |
|---|---|---|
| **Fluid Predator-Prey** | 2 predators needed adjacent to capture; prey stochastic (0.3 stay / 0.175 each dir, flees predator range); 100-step episodes; single occupancy; ID-ordered movement | Main comparison: 21×21 grid, **42 prey**, start 2 agents, cap 10, capture reward `P=5`, `c_step=0.01`; **SIP** payoff with `c_spawn=10`; **SCP** with `c_spawn=50`. Ablation: 25×25, prey ~ Multinomial{20,40,60,80}, SIP, spawn cost 10 |
| **Fluid LBF** | Agents with levels load food when summed adjacent levels ≥ food level; reward shared proportional to contributed level; **child inherits parent's level** | Initial levels {1,2}, foods {2,3,4,5}, cap 4, `c_spawn=1.0`, `c_step=0.025`. Optimal: exactly one extra **level-2** child spawned by the level-2 parent |
| **PuddleBridge** | 8×8; goal reward 10 shared; puddles hold ≤2 agents; bottom of a 2-stack is immobilized and can only spawn; top can move/spawn; random gate blocks easy route | `c_spawn=1.0`, `c_step=0.1` in the experiment (README defaults differ: 0.5 / 0.01). VDN **without parameter sharing** |

Observation design (important for credit): PP agents see an 11×11 window plus own coords/ID, **previous joint action**, a **parent indicator = number of children that agent has spawned**, and current prey/agent counts. LBF is fully observed (`obs_dim = 3·N_food + 6·N_agents + 2`, including alive flags, parent indicators, previous actions). PB uses a local tile grid with stacked-agent ID slots plus previous joint actions.

### 3.3 Exploration tricks the paper found necessary
- Each training episode **randomizes initial population size and the per-episode population ceiling** (ceiling also fed to the agent; replaced by true cap at eval). LBF randomizes initial levels; PB places extra initial agents adjacent to spawn.
- For ε-greedy methods (IQL/VDN), a **separate `ε_spawn`** for the spawn action increases linearly over training (max 0.05–0.2 depending on env/algo), so agents learn navigation before population expansion.

### 3.4 Algorithms, hyperparameters, and headline results
- Algorithms: **IQL, VDN, PPO, MAPPO** (+ MAPPO with full-state critic on PP). Framed as *per-agent-return* (IQL/PPO) vs *joint-return* (VDN/MAPPO) optimizers.
- Reported hyperparameters (appendix Tables 1–5): PP value methods lr 1e-3→1e-4, γ=0.99, 1024 envs, replay ratio 16, ε=0.1, ε_spawn max 0.1 (IQL) / 0.05 (VDN); PPO/MAPPO lr 1e-4, rollout 20, GAE λ=0.9, clip 0.2, entropy 0.05, 5 epochs × 20 minibatches. LBF uses 10k/20k envs, batch 16384 for value methods, γ 0.9 (VDN/IQL) / 0.99 (MAPPO). Networks: dueling Q 128→256→256 + LayerNorm + dropout (value); 4-layer 64→128→256→128 actor-critic (policy); PB uses a small CNN + dueling heads, no sharing.
- Results to reproduce qualitatively:
  - **SIP Predator-Prey**: VDN balances cost/benefit and settles around **6 agents**; IQL/PPO under-spawn because per-agent payoff dilutes.
  - **SCP Predator-Prey**: optimum is max population despite high spawn cost; VDN/MAPPO reach it, IQL/PPO do not.
  - **Prey-count ablation**: fluid VDN tracks prey abundance (more prey → more agents; R²=0.95 linear relation in their density plot) and matches the best fixed group at each density.
  - **LBF**: VDN/PPO/MAPPO learn the optimal single level-2 spawn; IQL noisier.
  - **PuddleBridge**: unshared VDN learns gate-conditioned behavior — one agent when gate open, spawn+stack bridge when closed.
- Evaluation protocol in the paper: normalized joint return `(R−R_min)/(R_max−R_min)` using min/max across **all algorithms and timesteps**, 1000 test episodes at 100 checkpoints, 5 seeds. *Caveat: this cross-algorithm min-max normalization can visually compress differences; our paper should report raw returns + CIs and treat normalized curves as secondary.*

---

## 4. The research gap and our positioning (novelty scan, round 1)

A first discovery round (alphaXiv keyword/embedding, OpenAlex) found **no other work using the "fluid-agent" framework** besides the original paper, and no direct parent→child spawn-credit method. The most important neighbor:

- **TOCA — *Turnover-Orthogonal Credit Assignment for Open-Team MARL***, arXiv [2610.02847](https://www.alphaxiv.org/abs/2610.02847) (Oct 2026). A permutation-invariant critic with event tokens decomposes credit into action effects, pure turnover effects, and interactions for agents joining/leaving/replaced. **Its central assumption is exogenous turnover**, and its limitations state verbatim: *"If the event itself is caused by an agent's action, removing q_E may remove legitimate action credit; endogenous turnover therefore requires explicit causal modeling."* **Our setting is exactly endogenous turnover**: the spawn event is chosen by a parent, carries a parent identity and a child type, and incurs an immediate cost. This is the cleanest differentiation and a mandatory related-work citation/baseline-adjacent discussion. Full report saved at [references/toca-2610.02847-report.md](references/toca-2610.02847-report.md).
- **RAO — Recursive Agent Optimization**, arXiv [2605.06639](https://www.alphaxiv.org/abs/2605.06639): LLM agents that spawn/delegate recursive instances; conceptual cousin (hierarchical spawn decisions) but a different substrate (language inference, no environment reward/credit across lineage).
- Established ingredients we will cite/use: **COMA** counterfactual baselines; **VDN/QMIX** value decomposition; **ROMA** emergent roles; attention/set critics (e.g., ATOC-style) and variable-agent architectures (MAT shows robustness to agent count); difference rewards.

**The gap in the paper's own code, concretely:** the env's `parents` field is only a **per-slot count of children spawned** (the observation's "parent indicator"). It does **not** record which child slot belongs to which parent, birth time, or child type. Spawn requests are credited to "the first `num_spawn` active requesters" in ID order, and new children occupy the next inactive slots. LBF's type rule is a single function `_decide_spawn_level(parent_level)` that currently `return parent_level  # placeholder logic; customize later`. So the two extensions our project needs — an explicit **lineage graph** and a **type menu** — are natural, localized modifications.

**A design warning:** if the high-level policy only chooses *whether to spawn* (an instantaneous action), "hierarchy" is just action factorization and is unlikely to beat a flat policy. For hierarchy to be a real contribution, the upper level must choose **temporally extended parent roles/options** (e.g., expand-and-guard / support-child / forage) within which spawning occurs, or temporally extend the spawn decision itself (commit to a child type + a support plan). The credit mechanism across the birth boundary is the more defensible novelty; hierarchy is its vehicle and an ablation.

---

## 5. Proposed technical plan

### 5.1 Codebase strategy (stack decision pending — see questions)

**Do not reimplement the environments from scratch.** Vendor `fluid-envs` into our repo (MIT; keep LICENSE/NOTICE and a pinned upstream commit), then extend. This removes the risk of subtly diverging dynamics (ID-ordered collision resolution, spawn-cost splitting, auto-reset) and lets us run the upstream contract tests as a regression suite.

Required env extensions (all additive; keep paper configs bit-compatible):
1. **Lineage state**: `parent_id[child_slot]`, `birth_step[slot]`, `child_type[slot]`, and an append-only **spawn-event log** `(t, parent, child, type, cap_before, success, context_summary)`. Keep the existing `parents` count for observation compatibility.
2. **Type system**: a small discrete type set (2–3) with parameterized differences (speed / capture strength or level / view range / spawn cost / maybe lifespan). Defaults reproduce homogeneous paper agents. Replace LBF's placeholder `_decide_spawn_level` with a type decision supplied by the action.
3. **Counterfactual support**: because env state is a functional JAX pytree, add a helper to **branch a state** and replay an alternative spawn action — used by the credit estimator and by evaluation oracles.
4. **Metrics hook**: per-step info already exposes `successful_spawns`, `parents`, `active_agents`; add per-agent captures/loads, child survival, and lineage contribution counters.

Algorithm stack options (the decision in the chat question):
- **Option A (recommended if comfortable in PyTorch): PyTorch trainers + official JAX envs through a vectorized wrapper.** Keep env stepping in JAX (`jax.vmap` over envs), expose batched numpy arrays to PyTorch. We own compact, readable VDN/MAPPO-style trainers (informed by EPyMARL, not necessarily running its runner — EPyMARL's fixed-`n_agents` buffer/runner needs variable-pop surgery anyway). Best debuggability for novel credit/hierarchy code; exact env fidelity; two runtimes coexist fine on small grids.
- **Option B (paper-native): all-JAX/Flax.** Direct use of env, easiest large-scale vectorization and cloud GPU, closest to appendix hyperparameters; custom credit/hierarchy and debugging are more demanding. JaxMARL can be referenced for MAPPO/VDN structure but version compatibility with current JAX should be checked before depending on it.
- **Option C: pure PyTorch port of the envs + EPyMARL.** One framework, but ~2.5k lines of subtle dynamics to port and validate; slowest path to the research questions. Not recommended now that official envs exist.

### 5.2 Method components (build in this order, each behind a config flag)

**M0 — Flat baseline with lineage instrumentation.** Flat action space (movement + no-op + spawn), parameter-shared actors, VDN first (paper's strongest and simplest joint-return method), then MAPPO. Variable slots via max-agent padding + active masks in buffers and critics. Log all spawn events. Target: reproduce *qualitative* spawn behavior on a **reduced** PP config within local compute (e.g., 8–11 grid, 8–16 prey, cap 6, 64–256 parallel envs), not the paper's 21×21/42-prey/1024-env setting.

**M1 — Spawn-event counterfactual credit (the core novelty candidate).** For each successful spawn event $e=(p\to c,\tau)$:
- Estimate a counterfactual spawn advantage
  $$A_e = Q^{\pi}(s_\tau,\mathbf a_\tau)\;-\;Q^{\pi}(s_\tau,\mathbf a_\tau^{\setminus p,\text{no-spawn}}),$$
  holding all other agents' actions fixed (COMA-style counterfactual over the parent's spawn action), with the critic conditioned on active set, lineage, and type. A learned event/lineage critic is the cheap estimator; a **branched-rollout estimator** in the JAX env (clone state, suppress spawn, roll out with current policies, average stochasticity) is the high-variance-free reference on small configs and an oracle for validating the learned estimator.
- Use $A_e$ to (i) give the parent's spawn logit a direct policy-gradient signal, and (ii) optionally propagate a lineage-weighted share of the child's future contribution back to the parent's high-level decision. Compare against the paper's shared-return/VDN credit.
- A simpler potential-based variant as a stepping stone: bootstrap the child's state value at birth into the parent's reward ($\gamma V_c(s_{\tau+1})$ style) so the immediate spawn cost is paired with the new agent's estimated value.

**M2 — Hierarchical spawn/role policy.** Per active agent: a high-level policy choosing among `{no spawn, spawn type k}` **and** a persistent role/option for the parent (e.g., `forage`, `expand`, `support-child`); low-level type-conditioned policy executes movement/interaction. Options terminate on conditions or after a horizon. Train end-to-end with MAPPO-style gradients plus the M1 event credit at the high level. Ablate hierarchy *without* special credit to separate effects.

**M3 — Heterogeneous types and a type-sensitive environment.**
- Types differ in meaningful parameters (suggested: *Scout* = larger view, normal strength, cheap; *Worker/Heavy* = higher capture/load strength, smaller view, expensive; *Runner* = extra movement chance, low strength). Spawn cost and upkeep can vary by type.
- Extend LBF first (minimal change: explicit type menu instead of level inheritance) to reproduce the known optimal-spawn result with our machinery.
- Then add **one new environment where type choice and timing are necessary**, e.g. a role-complement foraging/rescue task with randomized demand mix (some targets need strength, some need scouting, some need speed), complementary capabilities, and non-trivial type costs — so a fixed team and a single-type fluid team are both suboptimal and an oracle type schedule exists for evaluation. This answers the context doc's "at least one additional environment" risk.

**M4 (optional, later) — Agent death.** Add removal conditions; lineage credit then spans child death; revisit TOCA's action–turnover interaction decomposition for the endogenous case.

### 5.3 Experiment tree (create nodes only when code is ready)

Proposed rounds; each node changes code/config on its own branch, run command stays fixed (`uv run ...` entry with a committed default config; variants are committed config edits, not CLI knobs).

1. **Baseline root**: vendored env + lineage hooks + flat VDN on reduced PP; smoke run (minutes) proving the snapshot→run→metrics path.
2. **Round 1 — flat reproduction / main baseline**: VDN vs MAPPO (and optionally IQL) on reduced PP under SIP and SCP; confirm spawn-cost sensitivity and spawn-count curves. This validates the harness against paper trends.
3. **Round 2 — credit assignment (first scientific round)**: siblings under the Round-1 winner: flat+event-counterfactual credit vs flat+potential shaping vs plain flat. Same architecture/params where possible.
4. **Round 3 — hierarchy**: hierarchy-only vs hierarchy+credit vs flat+credit (factorial isolation of hierarchy and credit).
5. **Round 4 — types**: typed flat vs typed hierarchy+credit vs fixed heterogeneous teams vs homogeneous fluid; on LBF and the new role env.
6. **Round 5 — generalization/robustness**: scale grid/population, prey-demand variability, seeds (≥5 for reported numbers), and one cloud run at paper scale if a backend is connected.

### 5.4 Metrics and evaluation rigor

- **Performance**: raw undiscounted joint return and success rate (primary), plus learning curves vs environment steps and wall-clock; sample efficiency (steps/threshold to reach X).
- **Spawn behavior**: spawn count/timestep, type distribution, cap-hit rate, spawn cost paid, parent distribution (is spawning concentrated?), and — where an oracle exists (small LBF/role env) — precision/recall of spawn timing and type vs the optimal schedule.
- **Lineage-aware**: child survival, child captures/loads/goal contributions, credit $A_e$ distribution by event type, correlation of attributed credit with realized child contribution (validation of the estimator).
- **Ablations**: hierarchy, event credit, type-awareness in a factorial design; parameter-count-matched controls so gains aren't just extra capacity.
- **Statistics**: ≥5 seeds for headline comparisons, mean ± 95% CI (or IQM/bootstrapped CIs per MARL evaluation best practice); fixed eval seeds; save checkpoints and event logs. Avoid the paper's cross-run min-max normalization as the primary metric.
- Log through the orx run/metrics contract (read `orx-compute/references/tracking.md` before writing the logger); keep artifacts dir for reports/figures only, not checkpoints.

### 5.5 Main risks and mitigations

| Risk | Mitigation |
|---|---|
| "Hierarchy" adds nothing because spawn is instantaneous | Make high level choose temporally extended roles/options; test hierarchy-only ablation; if no gain, pivot the paper's center to credit + types |
| Counterfactual estimator biased/high variance | Validate against branched-rollout counterfactuals on small deterministic-ish configs; use COMA-style joint-action baselines; report estimator calibration vs realized child contribution |
| Results only on toy grids | New role-complement env with oracle; include PuddleBridge (spawn-as-bridge) and scaled PP; cloud runs for scale |
| Variable-population bugs (slots, masks, auto-reset, cost splitting) | Keep upstream contract tests; add lineage/event tests; tiny hand-specified trajectories as unit tests before any training |
| Local hardware too slow / disk full | Reduced configs for science (relative comparisons need not match paper scale); clean uv/docker caches; connect cloud before scale-up |
| Novelty collision (TOCA-style open-team credit) | Cite and explicitly differentiate endogenous lineage credit; monitor arXiv via periodic discovery; consider TOCA as an additional baseline on our env if feasible |
| Two-framework hybrid complexity (if Option A) | Thin wrapper with its own contract test (JAX state ↔ numpy); keep all NN code in one framework; pin lockfile |

---

## 6. Immediate next steps after the stack/compute decisions

1. Create the baseline experiment node and scaffold the repo: `envs/fluid/` (vendored + lineage), `fluid_rl/` (trainers, models, buffers, credit, hierarchy), `configs/`, `tests/`, `scripts/`; pin Python 3.12 and a lockfile.
2. Add the vectorized env wrapper + lineage/event tests; run upstream contract tests in-repo.
3. Implement the smallest flat VDN training loop on reduced PP; get one local run through `orx exp run` with metrics and a spawn-event log.
4. Verify it learns *something* sensible (spawn count responds to cost) before building M1.
5. Schedule a proper related-work pass (TOCA full read; COMA/QMIX/ROMA/options/feudal/variable-pop MARL) before writing the paper's positioning.

---

## 7. Key references

- Fluid-Agent RL paper: https://www.alphaxiv.org/abs/2602.14559 (full text: [references/fluid-agent-paper-fulltext.md](references/fluid-agent-paper-fulltext.md))
- Official environments: https://github.com/shishir13sharma/fluid-envs (MIT; verified at commit `6f0ac76`, 2026-07-10)
- TOCA (closest credit-assignment neighbor; exogenous turnover): https://www.alphaxiv.org/abs/2610.02847 (report: [references/toca-2610.02847-report.md](references/toca-2610.02847-report.md))
- RAO (recursive spawn/delegation, LLM agents): https://www.alphaxiv.org/abs/2605.06639
- Original project brief: [references/original-project-context.md](references/original-project-context.md)
