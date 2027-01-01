# The Testbed Has an Interior Spawn Optimum — SECA-2 Specification

*2027-01-01 · After fresh-eyes review #2 (msg_e808d117) and independent 128-seed verification.*

## The economy is NOT flat — the policy overshoots a sharp optimum

A paired spawn-budget intervention on the **same 128 fixed layouts** (seed base 20270101), using the baseline final checkpoint (`8ced9506`, `70fab89`), substitutes each over-budget spawn with the policy's best non-spawn action. Data: [budget_sweep_128_final.json](spawn-advantage-validation/budget_sweep_128_final.json) / [.csv](spawn-advantage-validation/budget_sweep_128_final.csv); script `scripts/budget_sweep.py`.

| Spawn budget B | Return mean ± SE | Captures | Spawns | Full success |
|---:|---:|---:|---:|---:|
| 0 | −1.22 ± 0.20 | 0.16 | 0.00 | 0.000 |
| 1 | −4.86 ± 0.53 | 1.62 | 1.00 | 0.000 |
| 2 | +3.36 ± 0.79 | 5.47 | 2.00 | 0.000 |
| **3** | **+10.03 ± 0.83** | 8.98 | 3.00 | 0.039 |
| 4 (=cap 6) | +5.57 ± 0.67 | 9.77 | 3.81 | 0.164 |

Paired marginal return of the B-th spawn (same layouts):

- 0→1: **−3.65 ± 0.56** (t = −6.5) — the first spawn alone is wasted (threshold task).
- 1→2: **+8.23 ± 0.88** (t = 9.3)
- 2→3: **+6.67 ± 1.04** (t = 6.4) — the expansion block 2→5 agents is where value appears.
- 3→4: **−4.46 ± 0.60** (t = −7.4) — the last spawn is return-negative but buys success (3.9%→16.4%).

**Interpretation:** the value belongs to the **expansion sequence/block** (grow 2→5, then stop), not to each instantaneous spawn or each child. Flat VDN spawns to the cap corner (B≈4, +5.6); the stopped child-credit SECA collapsed to the no-spawn corner (B=0, −1.2). The interior B*=3 (+10.0) leaves **+4.5 return (~80%) of causal headroom** on the same checkpoint, plus a return/success Pareto tradeoff at B=4. This is a stronger paper result than "the economy is broken": the current 11²/12-prey/cap-6 config already contains the exact credit/timing defect the project studies.

Reviewer #2 independently reproduced these numbers bit-for-bit and added: on the 24-prey/cap-10 cell the optimum is **B=6 (8 agents) ≈ +34** vs cap B=8 ≈ +17; the best calibration checkpoint (700–850k, ~26.5 return / 23.1 captures / 34% success) was **not saved** (only 500k and the degraded 1M point) → need top-k/100k checkpointing.

## Evaluation hardening (committed on the SECA-2 branch)

- Fixed dead-code `return` in `evaluate_fixed_bank`; per-episode records now opt-in.
- Dev bank **128** episodes (SE ~0.66; ~5 s); reserve a disjoint seed base as the untouched **test bank** for final claims (avoid selection-bank reuse across many checkpoints/cells).
- Checkpoint every 100k **and** retain top-k by dev-bank score; report best AND last on the same bank.
- Disk: removed the two stopped SECA run `.venv`s + `uv cache clean` (~3.3 GB).

## SECA-2 experiment specification (next node, ≥3 seeds)

**Core idea — sequence/block-level TEAM counterfactual spawn credit through a separate spawn head**, not a regression target on the shared Q trunk:

1. **Expansion-block action:** high-level decision `{stay, grow-by-k (k=1..K), stop}` over a temporally extended block; the block initiator (parent) is credited via the lineage graph. This is the hierarchy/option the data now forces.
2. **Team marginal target for the block:** paired rollout `G(grow block) − G(stay)` from the same state (the existing `counterfactual.py` oracle, extended from one spawn to a block and run at small scale / distilled), or a VDN-additive joint-Q counterfactual for the instantaneous version. Team scope captures the enablement externality; block scope handles threshold contingency.
3. **Separate spawn/stop head + policy-gradient/advantage term**; keep movement/capture Q objective and optimizer separate (the SECA-1 shared-Adam regression fought the TD loss and VDN loss grew to ~1800).
4. **Conditions (identical architecture/steps/seeds):** flat VDN (cap corner), **SECA-2 block team-credit**, old child-credit SECA as ablation, and a **trained `allow_spawn=false` VDN** control (the config flag exists; no run yet — the masked-spawn eval is only an execution intervention, not a trained control).
5. **Pre-registered endpoints on the held-out 128 test bank at matched steps:** return, full-success, spawn count, and distance to the budget-oracle B* (3 on 12/6; 6 on 24/10); report the return–success Pareto curve.
6. **Success criterion:** across ≥3 seeds, mean spawn count moves off both corners toward B* and held-out return beats flat VDN with a paired CI excluding 0, without collapsing success to the no-spawn corner.
7. **Stop/pivot rule:** if a correctly-scoped, stable team/sequence advantage still cannot beat flat VDN or approach B*, the credit hypothesis is weak on Predator-Prey → pivot to **LBF** (known optimal single level-2 spawn; clean type/timing oracle) or the role-complement env, rather than scaling PP to 21².

## Operational notes

- All training is seed 0 so far; absolute convergence claims are not made. Matched-step relative comparisons are valid.
- Paper scale (21²/42/cap10, 5 seeds, 1000 test episodes) remains the final-claim regime, not the calibration regime.
- The first spawn always occurs at t≈0 in the oracle events; the value is in the 2nd–3rd spawns — direct evidence for block/sequence credit.
