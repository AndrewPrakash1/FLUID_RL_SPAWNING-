# Fair-shaping control: flat VDN + oracle population potential (run 45743735)

**Question (fresh-eyes review, msg_bb0295ad):** Was SECA-2 v3's +5 return gain over
flat VDN merely the oracle population potential $\Phi=[0,0,0,13.75,27.5,41.25,46.79]$
hand-coded into the spawn head's team reward, or does the separate spawn head +
centralized team critic do real work?

**Control run:** node `49d25365-09d0-4300-8be1-369303b0ecfa`, branch
`orx/seca-2-control-flat-vdn-oracle-potential`, commit `725a158`, run
`45743735-f227-4f7b-98c0-0a1bf6c28109` on the Race RTX 3090 (SSH backend),
`device: cuda`, 1M env steps, seed 0.

Same 12-prey / cap-6 economy, same flat VDN Q-network (SPAWN stays in the per-agent
Q, argmax and next-state max; no separate spawn head or team critic), but every
training team reward is shaped with the identical oracle potential:
$r' = r + \gamma(1-\text{done})\Phi(n') - \Phi(n)$, split evenly over active agents.
Periodic/final evaluation uses the true unshaped environment reward.

## Result (128-layout fixed banks, dev base 20270101 / held-out base 20270201)

| policy | bank | return | captures | success | spawns | agents |
|---|---|---|---|---|---|---|
| **SECA-2 v3 final** (seed 0) | dev | **10.77 ± 0.59** | 9.78 | 14.8% | 3.38 | 5.38 |
| **SECA-2 v3 final** (seed 0) | held-out | **9.50 ± 0.58** | 9.67 | 10.9% | 3.44 | 5.44 |
| Flat VDN baseline | dev | 5.38 ± 0.66 | 9.73 | 14.1% | 3.81 | 5.81 |
| Flat VDN baseline | held-out | 4.60 ± 0.70 | 9.49 | 14.1% | 3.77 | 5.77 |
| Control final (1M) | dev | **−8.35 ± 0.91** | 7.52 | 0.0% | 4.00 | 6.00 |
| Control final (1M) | held-out | **−8.87 ± 0.94** | 7.41 | 0.0% | 4.00 | 6.00 |
| Control best (step 700672) | dev | 8.05 ± 0.39 | 10.77 | 15.6% | 4.00 | 6.00 |
| Control best (step 700672) | held-out | 7.00 ± 0.45 | 10.55 | 14.1% | 4.00 | 6.00 |

Paired per-layout differences (same 128 layouts):

| comparison | bank | Δreturn | t | Δcaptures | Δsuccess | Δspawns |
|---|---|---|---|---|---|---|
| control final − baseline | dev | −13.73 ± 1.22 | −11.29 | −2.22 ± 0.28 | −14.1pp | +0.19 |
| control final − baseline | held-out | −13.47 ± 1.32 | −10.21 | −2.08 ± 0.30 | −14.1pp | +0.23 |
| control best − baseline | dev | +2.67 ± 0.74 | 3.62 | +1.03 ± 0.19 | +1.6pp | +0.19 |
| control best − baseline | held-out | +2.40 ± 0.80 | 3.02 | +1.05 ± 0.20 | +0.0pp | +0.23 |
| control final − SECA-2 final | dev | −19.12 ± 1.06 | −18.04 | −2.27 ± 0.22 | −14.8pp | +0.62 |
| control best − SECA-2 final | dev | −2.72 ± 0.73 | −3.72 | +0.98 ± 0.18 | +0.8pp | +0.62 |
| control best − SECA-2 final | held-out | −2.50 ± 0.68 | −3.69 | +0.88 ± 0.18 | +3.1pp | +0.56 |

## Learning curve behaviour

The control never learned to stop at 3 spawns: every fixed-bank eval had
`spawn_mean = 4.0` (cap) and `final_agents = 6.0`. Its dev return oscillated
wildly across training: −20.35 (50k), −8.79 (100k), −11.45 (150k), −12.97 (200k),
−6.64 (250k), −7.42 (300k), −3.83 (350k), −7.42 (400k), −11.60 (450k), +0.29
(500k), +2.04 (550k), +7.61 (600k), +4.87 (650k), **+8.05 (700k, best)**, +7.87
(750k), +4.34 (800k), −1.29 (850k), +1.73 (900k), −7.11 (950k), −8.35 (final).
The peak at 700k has more captures (10.77) than SECA-2 final (9.78) but pays for
4 spawns and 6 agents instead of 3.38 / 5.38, and its return is 2.7 below SECA-2
final.

## Interpretation

- **Oracle potential shaping on flat VDN does not reproduce SECA-2.** The control's
  final checkpoint is far worse than both SECA-2 (−19.1 return paired) and the
  unshaped baseline (−13.7); even its best checkpoint trails SECA-2 final by
  −2.7 dev / −2.5 held-out (both t ≈ −3.7, significant) and only beats baseline
  by +2.7 / +2.4.
- **Flat VDN cannot convert the potential into the stop rule.** With SPAWN still
  in its shared per-agent Q, the policy spawns to the cap (4.0) in every eval,
  even though the shaped reward makes the 4th spawn negative; the shaping mostly
  bloats TD targets (MSE loss ~60–100 vs ~25–30 unshaped) and destabilises late
  training.
- **The separate spawn head + team critic is doing real work**: SECA-2 final
  learned ~3.4 spawns and holds +10.77 / +9.50 without collapsing, which neither
  unshaped flat VDN (3.81 spawns, 5.38 / 4.60) nor oracle-shaped flat VDN
  achieves.
- **Caveat that remains:** SECA-2's potential is still oracle-derived from the
  budget sweep, and it has only seed 0 (final checkpoint is a noisy endpoint of a
  late-training oscillation). Replication seeds 1 and 2 are now running on the
  GPU host, and the next algorithmic step is a head variant with a *learned*
  (not oracle) population/block value plus hierarchical/typed spawning.

## Artifacts

- This directory mirrors the run: `metrics.jsonl`, `metrics_summary.json`,
  `spawn_events.csv`, `run.log`, `configs/run.yaml`, `checkpoints/`,
  `eval_{final,best}_{20270101,20270201}.json`, `paired_summary.json`.
- SECA-2 and baseline eval JSONs used for pairing are in
  `seca-2-run-1035cead/`.
