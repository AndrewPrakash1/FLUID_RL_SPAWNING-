# SECA-2 v3 seed 1 replication — run caae8464

Node `eed41ad1-d758-49f2-9754-5893d6de91d0`, branch `orx/seca-2-v3-seed-1`,
commit `f6cfb65` (device cuda), 1M env steps, seed 1. Paired layout-level
comparison on the fixed 128-layout banks (dev base 20270101, held-out base
20270201); 128 paired layouts per bank.

| bank | method | return | captures | success | spawns |
|---|---|---|---|---|---|
| dev | SECA-2 seed1 final | 7.97 ± 0.70 | 10.05 | 10.2% | 3.69 |
| dev | SECA-2 seed1 best (751616) | 8.26 ± 0.53 | 10.45 | 12.5% | 3.88 |
| dev | SECA-2 seed0 final | 10.77 ± 0.59 | 9.78 | 14.8% | 3.38 |
| dev | flat VDN baseline | 5.38 ± 0.66 | 9.73 | 14.1% | 3.81 |
| dev | flat VDN + oracle potential final | −8.35 ± 0.91 | 7.52 | 0.0% | 4.00 |
| dev | no-spawn control | 9.29 ± 0.68 | 2.26 | 0.0% | 0.00 |
| held-out | SECA-2 seed1 final | 5.72 ± 0.75 | 9.77 | 9.4% | 3.77 |
| held-out | SECA-2 seed1 best | 9.12 ± 0.55 | 10.54 | 11.7% | 3.84 |
| held-out | SECA-2 seed0 final | 9.50 ± 0.58 | 9.67 | 10.9% | 3.44 |
| held-out | flat VDN baseline | 4.60 ± 0.70 | 9.49 | 14.1% | 3.77 |
| held-out | flat VDN + oracle potential final | −8.87 ± 0.94 | 7.41 | 0.0% | 4.00 |

Paired (layout-level) return differences vs baseline:

- seed1 final: dev +2.59 ± 1.00 (t=+2.58, 72W/56L); held-out +1.12 ± 1.00 (t=+1.12, 66W/62L)
- seed1 best: dev +2.88 ± 0.85 (t=+3.37, 73W/55L); held-out +4.52 ± 0.88 (t=+5.14, 86W/42L)

Paired vs SECA-2 seed 0 (final vs final):

- dev −2.79 ± 0.88 (t=−3.17, 40W/88L); held-out −3.78 ± 0.91 (t=−4.16, 37W/91L)

Periodic 128-bank evals late in seed-1 training swing to −12.19 with 4.0
spawns (steps 950k–1M), then the final checkpoint jumps back to 7.97. The
separate spawn head again beats the flat baseline, but does not robustly
reproduce seed 0's 10.77 and never settles at B*=3 (final 3.69 spawns).
Combined with the fair-shaping control (oracle potential alone fails), this
supports the pivot to Fluid LBF typed hierarchical spawn.
