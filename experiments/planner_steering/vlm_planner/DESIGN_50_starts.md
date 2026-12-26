# `vlm_planner`, n = 50: Astra live on all 50 start states of task 46 (2026-12-20)

**Question**: the v3 result (pi0 alone 2/5, Astra + noise 5/5, Astra + residual 5/5) has 5 episodes, and the prompt and the
gripper latch were changed after looking at the same 5 starts. Does it hold on all 50 start states?

**Control / treatment**: pi0 alone · Astra + noise (`--steer noise`) · Astra + residual (`--steer direct`). Same settings as
`run.sh v3`: libero_90 task 46 (soup -> basket), gpt-6-astra / medium, refine 5, row-wise solve, gripper latch, 400 steps.

**Episodes**: seeds 100–149 = the 50 official initial states (seed % 50). Seeds 100–104 are the existing runs (v2_baseline, v3_noise,
v3_direct); 105–149 are new and were never used for tuning. Blocks of 5 seeds, all three arms per block (seed-major), so that a
stop (Astra usage limit) leaves paired data.

**Metrics**: task success (Wilson 95 % interval), exact McNemar test on the same starts; steps and Astra calls per episode.

**Decision rule** (fixed before the run, on the 45 new starts)
- Steering helps: noise − pi0 alone and residual − pi0 alone both have p < 0.05.
- Residual better / noise better: paired p < 0.05; otherwise "no clear difference".
- Report all 50; if the 45 new starts differ from the first 5 by more than the interval, show the 45 only.

**Caveats**: one task; Astra gets exact object positions from the simulator; Astra is not deterministic.

**Done when**: 9 blocks × 3 arms are complete, `runs/planner_steering/vlm_planner/n50_report/summary.md` is written and exported.
