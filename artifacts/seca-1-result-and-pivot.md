# SECA-1 Result: Why Lineage Child-Contribution Credit Over-Penalizes Spawns — and the Pivot

*2027-01-01 · Node `28cb8323` · runs `bb156749` (v1 target) and `fb265128` (corrected target), both stopped at a clear checkpoint. Parent baseline `8ced9506` (done).*

## TL;DR

The first credit-assignment method was implemented correctly and ran, but **both target formulations drove the greedy policy to never spawn**. Analysis shows this is not an implementation bug in the learning loop — it is (1) a credit-scope problem: charging the full spawn cost to one parent event while crediting only the child's *own* captures misses the spawn's team-enablement effect, and (2) an **environment-economics problem**: in the reduced 12-prey / `c_spawn=10` config, total return is nearly flat across population sizes 2–6, so "don't spawn" is locally rational and return cannot discriminate good spawn decisions. The next round must fix the **testbed's decision pressure** and use **team-level counterfactual** credit.

## What was run

| Run | Target | Outcome |
|---|---|---|
| `bb156749` (commit `cb63a43`) | `−c_spawn + child's private discounted broadcast reward` | All ~3,900 targets ≈ **−8** (full 10 cost vs ~1/n reward share); `Q_spawn → −8.1`; eval never spawns. Cancelled @922k. |
| `fb265128` (commit `ccf8c85`) | `−c_spawn + γ·P·(fractional capture credit of child) + upkeep`, joint scale, coef 0.5 | Targets spread in smoke (−1…+3.35) but in full training plateaued **≈ −7.5**; across 12 greedy evals (51k–550k) **0 spawns, 2 agents**, captures **1.1–2.7** vs parent **~10.4** at matched step; success 0 vs ~0.09; return comparable only via avoiding spawn cost (**5.5 vs 6.2**). Aux loss rose 0.1→**24–59**, VDN loss →**~1800** late. Cancelled @860k. |

Data: [seca-1-run-fb265128/](seca-1-run-fb265128/) (`metrics_full_to_860k.jsonl`, `spawn_events_full.csv`); earlier diagnostic [spawn-advantage-validation/spawn-credit-diagnostic.md](spawn-advantage-validation/spawn-credit-diagnostic.md).

## The economics explain the apparent contradiction

Predator-Prey, size-inverse payoff (SIP), `P=5`, `c_spawn=10`, `c_step=0.01`, 12 prey, cap 6, start 2. Joint reward per captured prey sums to `P` (SIP normalization), and each spawn costs 10 joint.

- **6-agent team, ~11 captures:** `11·5 − 4·10 − ~6·0.01·100 ≈ 55 − 40 − 6 = +9` (baseline best eval 10.9).
- **2-agent team, ~2 captures:** `2·5 − 2·0.01·100 ≈ 10 − 2 = +8` (SECA eval ~8).

So return is **flat (~8–9)** between a small low-capture team and a large high-capture team after spawn costs. The baseline's 6-agent strategy is not more *efficient on return*; it buys task success (all 12 prey) with spawn cost. A credit signal that correctly charges spawn cost therefore suppresses spawning — the method is behaving as designed on return, but the benchmark cannot show the intended "spawn the right number" benefit because over- and under-spawning are return-equivalent here.

The paper avoided this with **variable prey abundance** (their Fig. 3: prey sampled from {20,40,60,80}, population tracks abundance) and a 21×21 / 42-prey grid. Our fixed 12-prey reduction removed exactly the pressure that makes population control valuable.

## Credit-scope problem

Even with correct joint-scale capture attribution, the target is **child-centric**: it counts prey the child personally helps capture. But a new predator's marginal value is largely that it makes **teammates'** captures possible (two-predator requirement, coverage, blocking). The branched-rollout oracle (`fluid_rl/credit/counterfactual.py` in the experiment branch) measures the **team** return difference and therefore includes this externality; the child-only target does not. This is why oracle advantages were positive for the threshold-crossing 3→4 spawn while the lineage target stayed negative.

## Pivot proposal (for the next round, after fresh review)

**Track A — make spawn decisions matter (do first).**
1. Variable-prey Predator-Prey: sample prey count per episode (e.g. {8,16,24} at our grid scale, or the paper's {20,40,60,80} on a larger grid), keep SIP and `c_spawn` calibrated so under-spawning is costly at high prey and over-spawning costly at low prey. Optionally sweep `c_spawn ∈ {2,5,10}` to find a regime where the optimal population clearly varies.
2. Fix evaluation noise: a **fixed eval-seed bank** (same prey layouts every checkpoint), ≥30–50 episodes, report mean ± CI; the 20-ep vs 32-ep discrepancy (10.9 vs 3.8) shows current eval is too noisy for close comparisons.
3. Re-establish the **flat VDN baseline on this testbed** as a child of `3e655d35`; this is the comparator every credit variant uses.

**Track B — team-level counterfactual credit.**
4. Replace child-only attribution with a **team marginal spawn target**: oracle paired-rollout advantage on a small config (already implemented), used to (i) validate a learned event critic and (ii) **distill** a spawn-advantage head from logged episodes; then RL fine-tune. Scalable alternative: COMA-style counterfactual baseline at the spawn event using an active-set centralized critic, or a team difference-reward.
5. Keep the lineage graph for *which parent/event* receives the team marginal — that parent–child assignment is still the project's novelty; only the **value** of the event changes from child-private to team-marginal.

**Ablations to preserve:** flat VDN vs child-credit (this result) vs team-credit; lineage routing on/off; `c_spawn`/prey-density sweep; later hierarchy and types.

## What this means for the paper story

This negative round is useful evidence: naive per-child reward propagation is insufficient in cooperative spawn settings because the externality is team-level — motivating exactly the counterfactual/team credit method. It should be reported as an ablation, not hidden.
