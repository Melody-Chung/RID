# `frs_vs_residual` follow-up: does noise beat the residual on the bowl tasks? (written 2026-12-25, before the run)

**Why**: stage 1 (coarse direction commands, pi0.5) shows no clear difference over the 12 main tasks: noise mapper 52/120, scaled residual 43/120, p = 0.14.
Split by object afterwards, the whole lead is on the three bowl -> plate tasks (13, 14, 36): 23/30 vs 13/30, p = 0.002; food 27/60 vs 28/60;
mugs and pan 2/30 vs 2/30. The split was made after seeing the data, and at full command strength the bowl gap is smaller (18 vs 14 of 30). It needs new starts.

**Control / treatment**: `blend` (scaled residual) vs `map_lam` (noise mapper, same strength), plus `base` (pi0.5 alone). All settings as in stage 1.
**Data**: tasks 13, 14, 36, new seeds 110-129: 60 new episodes per arm, paired starts. Seeds 110-119 of all arms run first.
**Metric**: task success; exact two-sided McNemar test, noise vs residual, on the 60 new pairs only.
**Decision rule**: *confirmed* if noise > residual with p < 0.05 on the new pairs. Otherwise we do not claim that noise wins on bowls.
The pooled n = 90 is reported next to it, not used for the decision.
**Caveats**: one command strength (0.53), one model, three tasks with similar bowls; exact positions come from the simulator.
**Done when**: `runs/mapper_vs_frs/frs_vs_residual/bowl_confirm/summary.json` exists and the result is recorded.
