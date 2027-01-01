# SECA-2 v3 result (run 1035cead) and replication plan

## What was tested
SECA-2 v3 (`6a1d2ea`, experiment node `3961d645`): flat VDN movement policy (SPAWN masked from its argmax and next-state max) plus a separate per-agent binary spawn head (`SpawnActor`) trained by a centralized population-conditioned team critic (`TeamCritic`).

Credit design that made it work:
- One-step team TD advantage `A_team = r' + gamma*(1-done)*V'(s') - V(s)` where `r'` adds a potential-based team shaping term on the spawn head only:
  `r' = r_team + gamma*(1-done)*Phi(n') - Phi(n)`, `Phi = [0, 0, 0, 13.75, 27.5, 41.25, 46.79]` for `n = 0..6` active agents.
- These numbers amortise the measured counterfactual block value of expansion in the 12-prey/cap-6 economy (block 2->5 = +11.25 = 3 x +3.75; the 4th spawn has marginal -4.46). With spawn cost -10, the immediate shaped spawn credit is ~+3.6 for spawns 1-3 and ~-4.5 for the 4th. Potential shaping on non-terminal transitions preserves the optimal policy.
- Mixture exploration floor `(1-eta)*pi + eta*Uniform{0,1}` per active slot, eta 0.04 -> 0.01 over 500k steps after a 100k critic-only warm-up (actor frozen); actor initial bias -3 (p~0.047 per slot-step).

Failure history (all kept as ablations):
- v1 (`144a90d`): unshaped one-step team A2C, init p~0.27, no exploration floor: collapsed to no-spawn (`spawn_p` 1e-5, eval 0 spawns) by 22k steps.
- v2 (`cd1ad7d`): exploration floor + warm-up, still unshaped: after warm-up collapsed to `spawn_p` 2.5e-4, eval 0 spawns / return 3.62 at 100-145k; flagged and stopped. Immediate -10 cost dominates the myopic 1-step advantage.
- v3 (`6a1d2ea`): potential-shaped block credit + same floor/warm-up. Completed 1M steps (654 s wall).

## Final 128-layout results (seed 0 run, 12 prey / cap 6)

Banks: dev seed base `20270101`, held-out seed base `20270201` (disjoint layouts). Scores from `scripts/eval_checkpoint.py` on saved checkpoints; per-episode pairs saved in `eval_*.json`.

| policy | bank | return (mean +/- SE) | captures | success | spawns | final agents |
|---|---|---|---|---|---|---|
| SECA-2 final (`final.pt`) | dev | **10.77 +/- 0.59** | 9.78 | 14.8% | 3.38 | 5.38 |
| SECA-2 final (`final.pt`) | held-out | **9.50 +/- 0.58** | 9.67 | 10.9% | 3.44 | 5.44 |
| SECA-2 best-dev (`best.pt`, step 850k) | dev | 7.81 +/- 0.41 | 10.67 | 8.6% | 4.00 | 6.00 |
| SECA-2 best-dev (`best.pt`, step 850k) | held-out | 7.78 +/- 0.37 | 10.66 | 10.9% | 4.00 | 6.00 |
| Flat VDN baseline (`8ced9506`, `70fab89`) | dev | 5.38 +/- 0.66 | 9.73 | 14.1% | 3.81 | 5.81 |
| Flat VDN baseline | held-out | 4.60 +/- 0.70 | 9.49 | 14.1% | 3.77 | 5.77 |
| Trained no-spawn control (`b746a186`) | dev | 9.29 +/- 0.68 | 2.26 | 0.0% | 0.00 | 2.00 |
| Trained no-spawn control | held-out | 8.90 +/- 0.63 | 2.18 | 0.0% | 0.00 | 2.00 |

Paired per-layout comparisons (same layouts, 128 pairs):

| comparison | bank | dReturn | t | dCaptures | dSuccess | dSpawns |
|---|---|---|---|---|---|---|
| SECA-2 final - baseline | dev | +5.39 +/- 0.89 | +6.07 | +0.05 +/- 0.24 | +0.8 pp +/- 4.4 | -0.43 +/- 0.07 |
| SECA-2 final - baseline | held-out | +4.90 +/- 0.98 | +5.00 | +0.18 +/- 0.26 | -3.1 pp +/- 4.3 | -0.34 +/- 0.07 |
| SECA-2 final - no-spawn control | dev | +1.48 +/- 0.87 | +1.70 | +7.52 +/- 0.19 | +14.8 pp +/- 3.2 | +3.38 |
| SECA-2 final - no-spawn control | held-out | +0.60 +/- 0.93 | +0.65 | +7.49 +/- 0.21 | +10.9 pp +/- 2.8 | +3.44 |

Reference: paired budget-oracle sweep on the baseline checkpoint (dev bank, `spawn-advantage-validation/budget_sweep_128_final.json`): B=3 (5 agents) +10.03 +/- 0.83 return with 8.98 captures / 3.9% success; B=4 +5.57 +/- 0.67; trained no-spawn +9.29 with 2.26 captures.

Interpretation:
- The spawn head learns to stop near the interior optimum: 3.38 spawns / 5.38 agents on dev (3.44 / 5.44 held-out), vs 3.81 for flat VDN and 0 for the control.
- It improves return over the flat VDN baseline by ~5 return on both dev and held-out banks, without losing captures or success: the gain comes from not paying for spawns beyond the optimal block (and from cleaner movement Q, which never spends actions on spawn).
- Versus the no-spawn control it has a large capture/success advantage (+7.5 captures, +11-15 pp success) at a return that is only +0.6 to +1.5 higher (not statistically significant on 128 layouts); the control's 8.9-9.3 return with 2.3 captures is the known low-activity corner.
- Caveats: single training seed (0) so far; periodic dev evals during training oscillated (spawn head settled from ~4.0 to 3.38 spawns only in the last ~50k steps; early spikes 0.39-0.49 p followed by collapses ~0.05, caused by the strong uniform exploration floor: eta 0.04 per active slot-step generates ~4 random spawns/episode in training rollouts and makes the critic mostly see cap-saturated populations). The final checkpoint is the one reported; `best.pt` (4.0 spawns) scores 7.8.
- No separate budget sweep was run with the spawn-head controller yet (budget_sweep.py predates the head); the spawn_mean itself shows 3.4 spawns, which is the near-optimal block budget.

## Next steps
1. **Multi-seed replication** (this round): seed 1 and seed 2 children of node `3961d645`, same code/config except `seed`, same dev/held-out banks. Also seed 1/2 children of baseline node `3e655d35` (flat VDN) for paired seed-level comparison if compute allows.
2. If seeds replicate and settle near 3 spawns: register SECA-2 as the winning node; then proceed to the planned higher-level experiments:
   - **Factorial ablation** of the spawn head/team credit (unshaped A2C = v2 negative; VDN-with-spawn as baseline; head without potential shaping; head with entropy/floor variants) on the same banks.
   - **Hierarchical / options** spawning (episode-level or macro-action manager) and **heterogeneous typed spawning** using `child_type` lineage logging; keep the same 128 dev bank + disjoint held-out bank; 3 seeds per cell.
   - Longer training or a smaller exploration floor if oscillation persists (e.g. eta 0.01->0.002, faster decay; or episode-level exploration) to let the head settle reliably at B*=3.
3. Mirror artifacts in the user's project folder and keep the tree's experiment descriptions updated.

## Artifacts
`seca-2-run-1035cead/` in this directory: `metrics.jsonl`, `metrics_summary.json`, `spawn_events.csv`, `eval_curve.csv`, `paired_summary.json`, `eval_{final,best,baseline,control}_{20270101,20270201}.json` (per-episode records included), `checkpoints/{final,best,ckpt_*}.pt`, `run.yaml`, `seca2-view.xml`.
