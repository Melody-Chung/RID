# `mode_commitment` — Commitment-Time Mode Steering (CTMS) in flow VLAs

程式碼：`experiments/policy_modes/mode_commitment/`（`common.py` 狀態/split/mode/probe/Ledoit-Wolf，`engine.py` GPU sampler，`collect.py` 每個 state 一個可續跑檔案，`analyze.py` 圖與統計）。
原始輸出（大，gitignored）：`runs/policy_modes/mode_commitment/<model>/<split>/sNNN.npz|json`。可分享結果：`results/policy_modes/mode_commitment/`（figs、summary.json、REPORT.md、logs）。
> 偏離原 prompt 的一點：x_k cache 放在 `runs/policy_modes/mode_commitment/`（gitignored），不放 `results/policy_modes/mode_commitment/`，避免把大檔案 commit 進 git；`results/policy_modes/mode_commitment/` 只放 log、圖、統計。

## §1 科學問題與假設

**記號與時間方向。** OpenPI 的 `sample_actions` 用 t: 1（純 noise）→ 0（action），`x_t = t·z + (1−t)·a`，Euler 一步 `x ← x − dt·v(x, t)`，dt = 1/K。本實驗用 k = 已完成的 Euler 步數：x_0 = z（t = 1），x_K = action chunk（t = 0），`t_k = 1 − k/K`，`τ_k = k/K`（τ 是「往 action 走了多少」）。mode(·) = 固定觀測下最終 action 的 cluster label（`primitives`/`noise_diversity` 定義：8 步 hand displacement 2-means 或 gripper split；real choice = 少數群 ≥ 20 % 且兩群中心距 ≥ 2 cm 或 gripper 指令不同）。

**背景。** off-the-shelf 的 noise z 不是 frozen flow VLA 可用的控制旋鈕：in-distribution noise 只在 VLA 本來就覺得可能的行為之間挑，而 `noise_diversity` 發現 sample 會落在哪個 mode 無法從 z 讀出。本實驗檢驗：在 10 個 Euler 步的中途，某個「commitment step」k*，mode 是否變得可讀、而且可以便宜地 steer。

| ID | 假設 | 預先登錄的檢驗 | Kill / 否證條件 |
|---|---|---|---|
| H1 可讀性 | 在 multimodal state，最終 mode 在某個 k* < K 時可由 x_k 線性解碼，而在 k = 0 接近 chance | 每個 state 的 logistic probe x_k → mode，N = 512，5-fold CV，executed block（rows 0–9 × used dims）。AUC(k) 曲線 | 對所有 k ≤ 8，median AUC(k) < 0.8 |
| H1' artifact | `noise_diversity` 的「noise 讀不出 mode」部分是樣本數 artifact（32 ≪ 維度） | 同一個 probe 在 k = 0，N = 32 / 128 / 512 | （資訊性，不 kill） |
| H2 commitment | flip susceptibility χ(k) 在 k* 急降。χ(k) = x_k 加上固定大小的 isotropic 擾動（ε = 0.25 × x_k 跨 sample 的 per-dim std）後積分完，mode 改變的機率 | 每 state 的 χ(k)，每個 base sample 64 個擾動。k* = 第一個 χ(k) < 0.1 的 k | χ(k) 線性下降沒有膝點（最大斜率 < 2 × 平均斜率） |
| H3 speciation law | 兩 mode 越遠，k* 越早。x = (1−τ)z + τa，兩 mode 相距 Δ（normalized action 單位）時，commit 在 τ* ≈ 2/(2+Δ) | 跨 state 的 Spearman(k*, Δ)；k* 對 τ* 預測作圖 | Spearman ρ > −0.2 |
| H4 steering | 沿 probe normal w_k 推 x_{k*} 能以 ≥ 80 % 成功率把 mode 翻成指定的那個，成本比推 z（k = 0）低，而且輸出看起來像目標 mode 的自然 sample | E3 steering benchmark | k* 的 flip rate < 0.6，或在相同 flip rate 下沒有任何 k 的成本優於 k = 0 |
| H5 實用性 | 對稀有 mode（p_B < 10 %），commitment-time steering 達到目標 mode 所需的 network evaluations（NFE）比 best-of-N 少 | 依 p_B 分組的 success vs NFE 曲線 | 每個 p_B 分組 best-of-N 都 dominate |

**新方法 CTMS（Commitment-Time Mode Steering）。**
1. 對目前觀測抽 N0 = 32 個 noise，一個 batch denoise。cluster 輸出；如果沒有 real choice，回傳一般 sample。
2. 在快取的 x_{k*} 上 fit 一個指向目標 mode B 的線性 probe（k* 來自 χ 曲線或每個模型的預設值）。
3. 取一條 trajectory，推 `x_{k*} ← x_{k*} + α·σ_k·w`，α 用 grid 上能翻成 B 的最小值，再積分剩下的 K − k* 步。

**為什麼重要（若成立的 claim）。** 「frozen flow VLA 的 mode selection 不是不可能，而是時機錯了。noise 在 k = 0 讀不出來，但在統計物理 speciation theory 預測的 commitment step 會變成一個線性、便宜的控制通道。」這給 planner 或人類一個不需重新訓練的 mode 選擇介面，也是唯一一個「作用在 noise 上」可能勝過 action residual 的區間。

**誠實的風險。** 只要 p_B ≥ 1/N，帶 mode filter 的 best-of-N 已經能以零 OOD 成本選到 mode B。CTMS 只會在稀有 mode 或很緊的 NFE 預算下勝出（H5）。若 H5 失敗，結果就變成分析貢獻（H1–H3），仍然有價值。

## §2 Benchmarks 與 splits
| 模型 | 資料 | 角色 |
|---|---|---|
| pi0.5-DROID（H = 15） | 184 張真實 DROID frame（offline） | 主實驗 |
| pi0-DROID（H = 10） | 同上 | 複製 |
| pi0-LIBERO（H = 50） | 517 個 `jacobian` state（含存好的 front/wrist/state，可離線重新 decode） | 複製 |

- dev/test 依 episode 切 50/50（LIBERO 依 task 分層），seed 0，存在 `results/policy_modes/mode_commitment/splits.json`。所有修正只看 dev；test 只在 S5 用凍結的方法跑一次。
- 分析在模型的 normalized action space；hand displacement（cm）只用來定義 mode 與解讀。
- 統計：跨 state bootstrap 95 % CI（1000 次）。

## §3 實驗（每個 state 一次 pass，見 `collect.py`）
- **E1**：N = 512 noise，快取所有 x_k（k = 0…10）的 executed block（float16）。probe：logistic（Newton，L2 λ = 1，標準化）。對照：shuffled label（floor）、final action probe（ceiling）、隨機 70 維投影、`noise_diversity` 式 N = 32 nearest-centroid。
- **E2**：χ(k)，ε ∈ {0.1, 0.25, 0.5}，每 mode 3 個 base（held-out sample），64 擾動；擾動加在完整 x_k（H × 32）上，尺度用每個 entry 跨 512 sample 的 std。對照：每 6 個 unimodal state 取 1 個，ε = 0.25（label 用 2-means 硬切）。
- **E3**：每個 steer state（real choice 或 rare mode）取 held-out 的每 mode ≤ 8 個 base，要求翻到另一個 mode。arm：T probe@k、C1 = T 在 k = 0、C2 random@k、C3 mean-diff@k、C4 best-of-N（解析式，由 512 sample 的 p_B）、C5 action residual、C6 renoise+reject@k（從 base 自己的 final chunk 做 SDEdit 到 t_k，最多 16 次）。α grid（σ_k 單位）= 0.5,1,1.5,2,3,4,6,8,12,16。probe 用 sample 0–383 fit，base 取 384–511（避免 leakage）。
- **E4**：實際 CTMS，只用前 32 個 sample（discovery）估 mean-diff 方向，NFE = 320 + k + (K−k)×嘗試次數；對比 best-of-N。

## §4 Stages

### S0 環境  — [x] 完成
- 狀態：OK。`.local/openpi/.venv/bin/python`（無 sklearn / pip / uv → probe、Ledoit-Wolf、AUC 自己用 numpy 寫）。GPU RTX 5060 Ti 16 GB，`XLA_PYTHON_CLIENT_PREALLOCATE=false`。
- 指令：`run.sh`（環境變數由 `scripts/common.sh` 設定）。
- checkpoint：`.local/cache/openpi/openpi-assets/checkpoints/{pi05_droid,pi0_droid}`、`.local/models/pi0-libero`。
- 斷線防護：所有 GPU/CPU 工作都在 tmux session `tks`（每個工作一個 window），整條 pipeline 寫在一個 shell script 裡（smoke → dev 收集 → 分析 → test → 自動報告），每個 state 一個檔案，crash 後重跑會跳過已完成的 state。
- splits：`results/policy_modes/mode_commitment/splits.json`。

### S1 Smoke test — [x] 完成（01:30）
- (a) 同 z → 同 action：bit-exact（det_max = 0）。(b) 快取 x_K vs OpenPI 原生 sampler：used dims 最大差 0.004–0.024（bf16、batch 1 vs 64，非 bit-exact，記為 caveat）。(c) N = 512 的 multimodal 比例 24 % vs `noise_diversity`（N = 32）28 %：整體比例一致；逐 state 的 flag 因樣本數不同不會完全一致。(d) E1–E4 全部 code path 跑通並出圖。
- runtime：E1 3 s/state（~170 traj/s），steer state 全套 ~60–70 s。
### S2 Real run（dev） — [x] 完成（04:26；三個模型）
- [x] pi0.5-DROID dev（92 state，37 分鐘）
- [ ] pi0-DROID dev（E1–E4）
- [ ] pi0-LIBERO dev（E1–E2）
### S3 圖與分析 — [x] 完成（F1–F7 dev，`figs/`；04:30）
### S4 自主迭代 — [x] 4 / 8 revision（R1–R3 支持、R4 部分支持）；停止理由：GPU 時間留給 S5
### S5 Confirmatory test run — [x] 完成（08:12；全部複製 dev）
### S6 Final report — [x] 完成（`REPORT.md`）
