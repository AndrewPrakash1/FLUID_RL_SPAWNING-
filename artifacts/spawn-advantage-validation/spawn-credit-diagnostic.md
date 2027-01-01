# Diagnostic: Is Flat VDN's Spawn Credit Correct?

*2026-12-31 · Baseline checkpoint run `8ced9506` (commit `70fab89`, 1.5M steps, final 32-ep eval return 3.83 ± 1.36, 9.4/12 captures, 3.8 spawns).*

Raw data: [events.csv](events.csv) (46 spawn events with paired Q/oracle advantages), [events_summary.json](events_summary.json), [population_curve.csv](population_curve.csv) (100 budget-controlled episodes), [population_curve_summary.json](population_curve_summary.json).

## Why this diagnostic

The flat VDN baseline learns to capture prey and grow the team, but the critic applies the same joint TD error to every agent's Q. The open question for the credit-assignment paper is whether the value attached to the **spawn action** tracks the actual causal contribution of each spawn. We test this two ways on the trained checkpoint.

## 1. Q counterfactual vs branched-rollout oracle (46 events, 12 episodes)

For each spawn event we record the Q-derived margin `Q(spawn) − max Q(non-spawn)` and a paired rollout oracle: clone the pre-spawn JAX state, suppress that parent's spawn, freeze *further* spawns in both branches (best non-spawn continuation), and compare discounted joint return to episode end (γ=0.99).

| Spawn order | n | Oracle advantage (mean) | Q advantage (mean) | Oracle > 0 |
|---|---:|---:|---:|---:|
| 2→3 (1st spawn) | 12 | **−5.98** | **+6.50** | 0% |
| 3→4 (2nd) | 12 | +0.82 | +2.22 | 58% |
| 4→5 (3rd) | 12 | −1.37 | +0.46 | 50% |
| 5→6 (4th) | 10 | **−6.24** | +1.18 | 10% |
| **All** | 46 | **−3.06** | **+2.65** | 30% |

Pearson correlation between Q and oracle advantage: **−0.15** (Spearman −0.09); sign agreement **30%** — below chance because the Q margin is positive for essentially every spawn while the oracle says the first and last spawns are usually value-destroying.

## 2. Controlled spawn-budget curve (20 episodes per budget)

Greedy policy with spawns blocked beyond a budget; blocked spawns are replaced by the agent's best **non-spawn** action (not stand-still).

| Max spawns | Final agents | Joint return (mean ± SE) | Captures | Ep length |
|---:|---:|---:|---:|---:|
| 0 | 2.0 | −1.25 ± 0.41 | 0.15 | 100 |
| 1 | 3.0 | −3.24 ± 0.92 | 1.95 | 100 |
| 2 | 4.0 | +4.52 ± 2.12 | 5.70 | 100 |
| 3 | 5.0 | +4.81 ± 2.58 | 7.95 | 100 |
| 4 | 5.85 | **+6.07 ± 2.00** | 9.90 | 92.7 |

## Interpretation

1. **There is a coordination threshold.** Two or three predators essentially cannot capture the fleeing, pair-required prey on an 11×11 grid (0.15 / 1.95 captures); four or more can. The first expensive spawn (cost 10) is therefore wasted before the team reaches critical mass — both the oracle (−5.98) and the budget curve (−3.24 vs −1.25) agree.
2. **Returns flatten after the team reaches ~4–5 agents.** Budgets 2–4 are statistically indistinguishable given the SE ≈ 2; the 4th spawn maximizes raw captures and early termination but its marginal return is small and the oracle judges the 5→6 spawn harmful (−6.24, 10% positive).
3. **The flat critic is over-optimistic and uncalibrated per spawn.** It assigns its largest spawn margin (+6.5) to the *first* spawn, which is the clearest waste, and cannot distinguish the valuable threshold-crossing spawns from redundant ones. Aggregate return still looks fine because good spawns compensate for bad ones — which is exactly why a joint-return method hides the credit problem.

**The target for SECA (spawn-event counterfactual advantage credit):** give the parent's spawn decision a parent-specific, causally-grounded signal so the agent learns spawn *timing* (do not spawn before the team can exploit the child) and *count* (stop near the return-optimal population), improving sample efficiency and reducing wasted spawn cost — not merely "spawn less."

## Caveats (do not over-claim)

- The oracle freezes later spawns in both branches; this isolates the marginal child but its continuation differs from the closed-loop policy, so oracle magnitudes (esp. middle spawns) are biased/noisy. The budget curve is the independent aggregate check and agrees on the threshold and first-spawn waste.
- n = 10–12 events per order and 20 episodes per budget; single seed and the `final.pt` checkpoint (the 1.45M periodic eval was stronger than the final 32-ep eval).
- The environment's prey count (12) and spawn cost (10) are reduced-scale; the paper's 42-prey / cap-10 economy makes late spawns more valuable. A prey-count/cost sweep is required before general claims.
- The critic's late-training MSE (~150) indicates inaccurate absolute Q values, which partly explains the bad Q margins; the credit method should be compared with a stability-matched baseline.

## Next experiment round

Branch the first credit method (SECA): a COMA-style counterfactual spawn baseline exploiting VDN additivity (`Q_i(spawn) − Q_i(best non-spawn)`), combined with lineage event masks so the signal updates the responsible parent's spawn action; validate its learned spawn advantages against this oracle and compare learning curves / spawn-cost efficiency / final return against the frozen flat VDN baseline, with the same architecture and loss.
