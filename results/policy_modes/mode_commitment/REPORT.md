# `mode_commitment` 報告：Commitment-Time Mode Steering（CTMS）在 flow VLA 上

> 狀態：完成。dev（調參）與 test（S5，方法凍結後只跑一次）都在；test 全部複製 dev 的結論（§4.2）。
> 程式碼：`experiments/policy_modes/mode_commitment/`；計畫與假設：`DESIGN.md`；相關工作：`related_work.md`。

## TL;DR（判定：**部分有料**；dev 與 test 結論一致）

1. **「commitment time」不存在**：三個模型的 k* 都是 0（mode 從 noise z 就決定了），H3 的 speciation law 被 kill（Spearman ρ = −0.12 / −0.03 / +0.16）；χ(k) 的大小與下降主要由「base 到一個近似線性邊界的距離」解釋（R4）。
2. **但 noise 讀得出 mode**：k = 0 的線性 probe AUC 0.91（pi0.5-DROID）/ 0.97（pi0-DROID）/ 0.89（pi0-LIBERO）；`noise_diversity` 的「讀不出」是樣本數 artifact（N = 32 時 AUC 只有 0.61–0.69）。mode 寫在「對應 action 維度的那一欄 noise」裡（gripper mode：87 % 權重在 gripper 欄）。
3. **在 z 上推，比在 action 上加 offset 自然**：沿 probe 推 z 1σ 就 100 % 翻 mode，輸出到目標 mode 的 Mahalanobis 比 1.15（1 = 自然樣本），**同一個 mode 差直接加在 action 上（action residual）是 1.58**；把同一個 action 差寫進 z（R2）也是 1.15。
4. **實用性看方向能不能重用**：每個 state 先抽 32 個 sample 找方向的 CTMS 輸給 best-of-N；但 gripper mode 的方向可以跨 state 共用（R3，免 discovery），稀有 mode（p_B < 5 %）在 80 NFE 達 100 % vs best-of-N 26 %。
5. 限制：DROID 是離線開環（沒有 rollout 成功率）；mode 是 2-means / gripper 切的；推得最好的仍只是「翻到另一個 VLA 本來就會做的 mode」，不是新行為。

最重要的一張圖：**F8**（`figs/F8_revisions_dev.png`）——左：同一個位移加在 noise 上（綠、藍、紫）vs 加在 action 上（紅）的自然度；右：免 discovery 的 noise 方向 vs best-of-N。

---

## 1. 問題與設定

**問題。** 固定觀測下，frozen flow VLA（pi0 / pi0.5）的輸出常有兩種以上的行為 mode（例如抓 / 不抓、往左 / 往右繞）。`noise_diversity` 發現用 32 個 sample 時「會落在哪個 mode」無法從 noise z 讀出，於是提出假設：mode 在 10 個 Euler 步的中途某個 commitment step k* 才決定，在 k* 推一下就能便宜地選 mode（CTMS）。

**記號。** OpenPI 的 sampler 從 t = 1（noise）走到 t = 0（action），每步 `x ← x − v/K`，K = 10。本報告用 k = 已走的步數：x_0 = z（noise），x_10 = action chunk。mode 的定義沿用 `primitives`/`noise_diversity`：8 步 hand displacement（cm）的 2-means，少數群 ≥ 20 % 且兩群中心距 ≥ 2 cm 才算「真的選擇」（choice）；gripper 指令分歧優先；另外把少數群 2–20 % 的叫「稀有 mode」（rare）。label 1 = 少數 mode（B）。

**模型與資料。**

| 模型 | 資料（離線、存好的觀測） | 角色 | dev state 數 | choice / rare / 對照 |
|---|---|---|---|---|
| pi0.5-DROID | 184 張 DROID frame（`noise_diversity`） | 主實驗（E1–E4） | 92 | 22 / 20 / 9 |
| pi0-DROID | 同上 | 複製（E1–E4） | 92 | 14 / 4 / 13 |
| pi0-LIBERO | 517 個 libero_90 task 33/46/58 state（`jacobian`） | 複製（E1–E2） | 242 | 13 / 17 / 36 |

- dev / test 依 episode 50/50 切（`splits.json`，seed 0）。所有 revision 只看 dev；test 只跑一次凍結的方法（k* 由 dev 決定 = 0）。
- 對照組（control）：每 6 個 unimodal state 取 1 個，用 2-means 硬切出兩個「假 mode」，跑同樣的分析。
- 統計：跨 state 的中位數，95 % bootstrap CI（1000 次），以下寫成「中位數 [CI]」。

**實驗。**
- E1：每 state N = 512 個 noise，快取 x_0…x_10 的被執行部分（rows 0–9 × 8 維 DROID / 7 維 LIBERO），每個 k fit 線性 probe（logistic、L2、5-fold CV AUC）。
- E2：flip susceptibility χ(k) = 在 x_k 加 ε·σ_k 的 isotropic 擾動後 mode 改變的機率（ε = 0.1、0.25、0.5；每 base 64 個擾動）。k* = 第一個 χ < 0.1 的 k。
- E3：要求把 held-out base 翻到另一個 mode。arm：T probe@k、C1 = probe@k=0、C2 隨機方向、C3 mean-difference、C4 best-of-N、C5 action residual（在 action 上加 μ_B − μ_A）、C6 renoise + reject（SDEdit 到 t_k 再重抽，最多 16 次）。推動大小 α（σ_k 單位）grid 0.5–16。probe 用 sample 0–383 fit，base 取 384–511。
- E4：實際的 CTMS（先抽 N0 = 32 找方向）vs best-of-N，success vs network evaluations（NFE），依 p_B 分組。

**健全性檢查（sanity）。** 同 noise → 同 action：bit-exact（三個模型的 det_max = 0）。批次引擎 vs OpenPI 原生 batch-1 sampler：DROID 最大差 0.004–0.034（bf16，batch 1 vs 64，normalized 單位）；LIBERO 13 個抽檢中 11 個差 0.007–0.016，但兩個 unimodal state（s337、s495）差 1.42 / 0.29，調查見 §6。to_env 的批次化與逐筆一致（差 0）。

## 2. 假設與結果（dev）

| ID | 預先登錄的 kill 條件 | 結果（dev） | 判定 |
|---|---|---|---|
| H1 可讀性 | 所有 k ≤ 8 的 AUC 中位數 < 0.8 | AUC(k=0) = 0.91 [0.89, 0.94]（pi0.5）、0.97 [0.95, 0.98]（pi0）、0.89 [0.86, 0.92]（LIBERO）；k = 10 → 0.99–1.00；shuffled label 0.50 | **不 kill**，但「k = 0 接近 chance」的前提不成立：從一開始就可讀 |
| H1' artifact | （資訊性） | k = 0 AUC 對 N：pi0.5 0.61 → 0.81 → 0.91（N = 32 / 128 / 512）；`noise_diversity` 式 nearest-centroid（N = 32）0.64 = 全猜多數 0.64 | **支持**：`noise_diversity` 的負結果是樣本數不足 |
| H2 commitment | χ(k) 沒有膝點 | χ(0) = 0.05（pi0.5 choice）、0.07（pi0）、0.07（LIBERO），從 k = 0 就 < 0.1 → k* = 0；膝點比 4.9 | 形式上不 kill，但**沒有中途 commitment**；R4：χ 的大小主要是幾何 |
| H3 speciation law | Spearman(k*, Δ) > −0.2 | ρ = −0.12（n = 22，p = 0.6）、−0.03（n = 14）、+0.16（n = 13） | **KILL**（三個模型一致） |
| H4 steering | k* 的 flip < 0.6，或沒有 k 比 k = 0 便宜 | k = 0 推 α = 1σ：flip 1.00；輸入 Mahalanobis 比 1.00（推完的 z 仍然典型）；輸出 in-mode 1.15 [1.10, 1.23] vs C5 action residual 1.58 [1.46, 1.90]；隨機方向 flip 0.12。成本隨 k 單調上升（k = 9：flip 0.50） | flip 部分成立；「k* 比 k = 0 便宜」不成立（k* 就是 0）→ 依條文 **KILL 第二項**，但 k = 0 的 steering 本身有效 |
| H5 實用性 | 每個 p_B 分組 best-of-N 都 dominate | N0 = 32 的 CTMS 每組都輸（p_B < 5 %：400 NFE 0.22 vs 0.76）；R3 免 discovery 版本在 p_B < 20 % 勝出 | 原版 **KILL**；R3 修正版翻案（gripper mode） |

「in-mode」= 輸出到目標 mode 樣本雲的 Mahalanobis 距離 ÷ 目標 mode 自然樣本的中位數距離；1 = 跟自然樣本一樣，越大越不像。

### 2.1 E3 各 arm 在 k = 0（pi0.5-DROID，n = 42 steer state；括號內為 pi0-DROID，n = 18）

| arm | flip（α ≤ 4σ） | 最小 α | 輸出 in-mode | jerk 比 |
|---|---|---|---|---|
| T / C1 probe push | 1.00（1.00） | 1.0（1.0） | 1.15（1.16） | 1.02（1.08） |
| C3 mean-difference | 1.00（1.00） | 1.0（1.0） | 1.17（1.16） | 1.01（1.03） |
| C2 隨機方向 | 0.12（0.12） | 6.5（6.5） | 2.33（2.14） | 2.22（1.46） |
| C5 action residual | 1.00（0.94） | — | 1.58（1.96） | 1.06（1.09） |
| C6 renoise + reject（k = 1） | 1.00（1.00），平均 1.5 次 | — | 1.09（1.11） | 1.02（1.03） |
| C4 best-of-N（完美 verifier） | 依 p_B | — | 1.00（定義） | 1.00 |
| R2 naive：Δaction 寫進 z（c ≤ 1） | 0.88（1.00） | c = 0.5（0.31） | 1.15（1.13） | 1.04（1.09） |

讀法：在 z 上推（任何「對的」方向）都比在 action 上加同樣的 offset 自然；但 resampling 類方法（C6、C4）仍然更自然，因為它們本來就是在抽自然樣本。

## 3. 圖

### F1 可讀性：AUC(k) 與樣本數（`figs/F1_readability_auc_vs_k_dev.png`）
![F1](figs/F1_readability_auc_vs_k_dev.png)
- 軸：左圖 x = Euler 步 k（0 = noise，10 = 最終 action），y = held-out AUC；實線 = probe 中位數 + 95 % CI，點線 = 隨機 70 維投影，虛線 = unimodal 對照，× = shuffled label。右圖 x = 每 state 的 sample 數 N，y = k = 0 的 AUC。
- 要看：H1 預測曲線在 k = 0 接近 0.5、某個 k* 才跳上去。
- 看到的：三條曲線從 k = 0 就在 0.89–0.97，平緩上升到 1.0；沒有跳躍。unimodal 對照（虛線）也一樣高 → 「可讀」不是多峰特有的，而是 noise → action 近乎線性（`jacobian` 的對角 Jacobian）。右圖：AUC 隨 N 上升，N = 32 時只有 0.61–0.69 → 解釋 `noise_diversity`。
- 對應：H1（前提錯）、H1'（支持）。

### F2 flip susceptibility χ(k)（`figs/F2_flip_susceptibility_dev.png`）
![F2](figs/F2_flip_susceptibility_dev.png)
- 軸：x = 擾動加在第 k 步，y = 擾動後 mode 改變的機率；實線 ε = 0.25σ（陰影 = CI），點線 ε = 0.1 / 0.5；水平虛線 0.1 = k* 門檻。
- 要看：H2 預測 χ 在 k* 之前高、之後驟降。
- 看到的：χ 從 k = 0 就 ≤ 0.1（除少數 rare state），之後緩慢降到 0；unimodal 對照與多峰幾乎一樣 → 沒有「commit 的那一步」。
- 對應：H2（k* = 0）。

### F3 k* vs mode 間距 Δ（`figs/F3_kstar_vs_separation_dev.png`）
![F3](figs/F3_kstar_vs_separation_dev.png)
- 軸：x = 兩 mode 的距離 Δ（normalized action 單位，log），y = commitment step；實心點 = k*（χ < 0.1），空心 = 第一個 AUC ≥ 0.9 的 k；黑線 = speciation 理論 τ* = 2/(2+Δ) 換成 k。
- 要看：點沿黑線往右下。
- 看到的：點幾乎全部貼在 k = 0，與 Δ 無關（ρ = −0.12 / −0.03 / +0.16）。
- 對應：H3 **kill**。

### F4 推動成本 vs 注入步 k（`figs/F4_steering_cost_vs_k_dev.png`）
![F4](figs/F4_steering_cost_vs_k_dev.png)
- 軸：上排 y = flip rate（α ≤ 4σ），下排 y = 成功翻轉所需的最小 α（log）；x = 注入步 k。
- 要看：H4 預測某個中途 k 最便宜。
- 看到的：k = 0–3 最便宜（α = 1σ、flip 1.0），之後成本上升、flip 下降；renoise + reject（粉紅）在晚的 k 掉得更快（可重抽的空間變小）；隨機方向（灰）幾乎翻不動。
- 對應：H4 第二項 kill：最早最便宜。

### F5 flip vs 輸出 OOD 成本（`figs/F5_pareto_flip_vs_ood_dev.png`）
![F5](figs/F5_pareto_flip_vs_ood_dev.png)
- 軸：x = 輸出 in-mode（1 = 自然），y = flip 成功率；藍線上的數字 = 注入步 k。
- 要看：哪個 arm 在左上角（翻得動又自然）。
- 看到的：best-of-N（1.00）、renoise（1.09）、probe / mean-diff 在 k = 0（1.15–1.17）擠在左上；action residual（紅，1.58 / 1.96）明顯偏右；隨機方向在右下。k 越大，probe push 越往右下。
- 對應：H4（steering 有效、k = 0 最好）；與 action residual 的比較是本專案主問題的答案。

### F6 success vs NFE，依 p_B 分組（`figs/F6_success_vs_nfe_by_pB_dev.png`；pi0-DROID 見 `_pi0_droid_dev.png`）
![F6](figs/F6_success_vs_nfe_by_pB_dev.png)
- 軸：x = network evaluations（log），y = 輸出落在目標 mode 的機率；橘 = best-of-N（完美 verifier），藍實線 = CTMS（先抽 32 個 sample 找方向），藍虛線 = 方向已知（amortized）。
- 要看：H5 預測稀有 mode（左兩格）CTMS 用較少 NFE。
- 看到的：實際 CTMS 在 320 NFE 前都是 0（discovery 本身就要 32 × 10 NFE），之後也沒超過 best-of-N（p_B < 5 %：0.25 vs 0.82–0.90）；方向已知時在 80 NFE 就 1.0。
- 對應：H5 原版 kill；說明瓶頸是「找方向」而不是「推」。

### F7 例子（`figs/F7_examples_dev.png`）
![F7](figs/F7_examples_dev.png)
- 軸：手的位移軌跡投影到兩個主成分（cm）；藍 / 橘細線 = mode A / B 的自然樣本，黑虛線 = base，綠 = 推 z 之後的輸出。
- 看到的：推完的輸出落在橘色（目標 mode）的群裡，形狀與自然樣本一致，而不是夾在兩群中間。

### F8 revision R2 / R3（`figs/F8_revisions_dev.png`）——**最重要的一張**
![F8](figs/F8_revisions_dev.png)
- 左（F8a）：x = 輸出 in-mode，y = flip。紅 = action residual（同一個 μ_B − μ_A 加在 action），綠 = 把同一個 Δaction 寫進 z（R2，k = 0、3、5），藍 = probe push，紫 = 其他 state 共用的 gripper 方向（R3）。
- 右（F8b）：免 discovery 的共用方向（紫）vs best-of-N（橘），依 p_B 分組（實線 < 5 %、虛線 5–20 %、點線 ≥ 20 %）。
- 看到的：**同一個位移，放在 noise 上 → in-mode 1.12–1.15；放在 action 上 → 1.58 / 1.96。** 共用方向在 p_B < 5 % 時 80 NFE 達 1.00 vs 0.26（pi0.5）/ 0.30（pi0）；在常見 mode（p_B ≥ 20 %）≤ 20 NFE 時 best-of-N 仍較好。
- 對應：R2、R3 支持；H5 對 gripper 稀有 mode 翻案。

### F9 revision R4：χ 是幾何（`figs/F9_chi_geometry_dev.png`）
![F9](figs/F9_chi_geometry_dev.png)
- 軸：x = base 到 k = 0 probe 超平面的距離 |m|（σ 單位），y = 實測 χ（每個 |m| 區間的平均）；黑線 = 純線性預測 Φ(−|m|/ε)。
- 看到的：χ 隨 |m| 下降，平均值對得上（0.077 vs 0.057、0.075 vs 0.075、0.094 vs 0.068），逐 base Spearman 0.37–0.52；但靠近超平面的 χ 只有 ~0.15（probe 只是真實邊界的估計），遠離時有 0.03–0.1 的尾巴。
- 對應：H2 的重新解釋——不是「某步才 commit」，而是「mode 邊界在 z 空間是一個近似線性的低維超平面」。

## 4. Revisions 與確認實驗

### 4.1 Revisions（dev，共 4 / 8，皆先寫下規則再執行）

| # | 觀察 → 修正假設 | 預測 / kill | 結果 |
|---|---|---|---|
| R1 | unimodal 對照也可讀 → mode 寫在對應 action 維度的 noise 欄 | gripper 欄佔比 > 0.5 / kill < 0.2 | **支持**：gripper choice 87 % [83, 90]、rare 74 %；只用 gripper 欄 AUC 0.95；零 fit 讀法（gripper 欄 row 0–7 平均）AUC 0.92；motion mode 90 % 在 row 0–7、主要是 joint 1。pi0-DROID 93 %、pi0-LIBERO 64 % 複製 |
| R2 | 方向就是「對應欄位」→ 不用 fit，把 Δaction 寫進 z 就行 | flip ≥ 0.8（c ≤ 1）且 in-mode < C5 / kill in-mode ≥ C5 | **支持**：flip 0.88 / 1.00，in-mode 1.15 / 1.13 vs C5 1.58 / 1.96 |
| R3 | gripper 方向跨 state 共用 → 免 discovery | flip ≥ 0.8 / kill < 0.6 | **支持**：flip 1.00（n = 19 / 7），in-mode 1.12 / 1.16；p_B < 5 % 80 NFE 1.00 vs 0.26 |
| R4 | χ 小在所有組都一樣 → 是幾何不是動力學 | Spearman > 0.5 / kill < 0.2 | **部分支持**：0.50–0.52（DROID）、0.37（LIBERO）；平均對得上，形狀不完全 |

沒跑的 revision 與理由：K = 20/40 grid、interval guidance、Feynman-Kac particle——它們是為了解析一個「中途的 k*」，資料顯示 k* = 0 且成本隨 k 單調上升，沒有東西可解析。停在 4 / 8 是因為剩下的 GPU 時間要留給 S5。

### 4.2 確認實驗（test split，S5，方法與 k* = 0 凍結，只跑一次）

test 的 state 與 dev 不同 episode；R3 的共用 gripper 方向**只用 dev state 估計**，套到 test（沒有 episode 重疊，是 R3 的乾淨檢驗）。

| 項目 | pi0.5-DROID dev → **test** | pi0-DROID dev → **test** | pi0-LIBERO dev → **test** |
|---|---|---|---|
| state 數（choice / rare / 對照） | 92（22/20/9）→ **92（28/13/9）** | 92（14/4/13）→ **92（13/7/12）** | 242（13/17/36）→ **275（31/23/37）** |
| H1 AUC(k=0)，choice | 0.91 → **0.92 [0.90, 0.93]** | 0.97 → **0.97 [0.97, 0.98]** | 0.89 → **0.89 [0.87, 0.91]** |
| H1' AUC(k=0)，N = 32 / 128 / 512 | 0.61/0.81/0.91 → **0.64/0.79/0.92** | 0.69/0.83/0.97 → **0.67/0.84/0.97** | 0.65/0.78/0.89 → **0.68/0.78/0.89** |
| H2 χ(0)（ε = 0.25）/ k* | 0.05 / 0 → **0.09 / 0** | 0.07 / 0 → **0.10 / 0** | 0.07 / 0 → **0.09 / 0** |
| H3 Spearman(k*, Δ)，choice | −0.12 → **−0.13（n = 28）kill** | −0.03 → **+0.30（n = 13）kill** | +0.16 → **+0.14（n = 31）kill** |
| H4 probe push k = 0：flip / 最小 α / 輸入 Mahalanobis 比 | 1.00 / 1.0 / 1.00 → **1.00 / 1.0 / 1.00** | 1.00 / 1.0 / 1.01 → **1.00 / 1.0 / 1.01** | （未跑 E3） |
| 輸出 in-mode：probe push vs action residual（C5） | 1.15 vs 1.58 → **1.09 [1.04, 1.12] vs 1.61 [1.27, 1.90]** | 1.16 vs 1.96 → **1.13 vs 1.54 [1.30, 1.72]** | — |
| R2 Δaction 寫進 z：flip（c ≤ 1）/ in-mode | 0.88 / 1.15 → **0.88 / 1.09** | 1.00 / 1.13 → **1.00 / 1.10** | — |
| R1 gripper choice 權重在 gripper 欄 | 87 % → **84 %（n = 6，6/6 最大）** | 93 % → **81 %（n = 3）** | 64 % → **81 %（n = 18，18/18 最大）** |
| R3 共用方向（dev → test）：flip（α ≤ 4）/ in-mode | 1.00 / 1.12 → **1.00 / 1.13（n = 13）** | 1.00 / 1.16 → **1.00 / 1.13（n = 9）** | — |
| R3 p_B < 5 %，80 NFE：共用方向 vs best-of-N | 1.00 vs 0.26 → **1.00 vs 0.30**（8 個 base） | 1.00 vs 0.30 → **1.00 vs 0.24**（16 個 base） | — |
| H5 原版（N0 = 32），p_B < 5 %，400 NFE：CTMS vs best-of-N | 0.22 vs 0.76 → **0.38 vs 0.83** | 0.50 vs 0.82 → **0.00 vs 0.73** | — |
| R4 Spearman(χ, χ̂) / χ̄ vs χ̂̄ | 0.52 / 0.077 vs 0.057 → **0.44 / 0.081 vs 0.067** | 0.50 / 0.075 vs 0.075 → **0.56 / 0.081 vs 0.054** | 0.37 / 0.094 vs 0.068 → **0.41 / 0.091 vs 0.070** |

結論：**所有 dev 的結論在 test 上複製**，沒有一個翻盤。H3 在三個模型的 test 都 kill；k* = 0；k = 0 的推動 100 % 翻轉且比 action residual 自然；R3 在乾淨的跨 episode 設定下仍然在稀有 gripper mode 勝過 best-of-N。test 圖：`figs/F*_test.png`（F8 test 見下）。

![F8 test](figs/F8_revisions_test.png)

**LIBERO sanity 追查結果（`rev/sanity_ref_pi0_libero.json`）**：s337 / s495 各取 8 個 noise 與 OpenPI 原生 sampler 比：被執行的 rows 0–9 最大差 0.004–0.011（與其他 state 同級）；大差（1.82 / 0.25）**只出現在 1 個 noise 的 rows ≥ 10**（不執行、也不進任何分析的後半段）。同一批 noise 換 batch 順序，我們的引擎差 0（無 batch 相依）。→ 不是引擎 bug，是單一 sample 在後段 horizon 的浮點放大；所有分析只用 rows 0–9，不受影響。

## 5. 與相關工作的比較

（完整表格與「已查 / 未查」標記見 `related_work.md`；沒有借用任何外部程式碼。）

| 工作 | steer 什麼 | 在鏈的哪裡 | 要訓練？ | 與本實驗的關係 |
|---|---|---|---|---|
| Biroli et al. 2024（2402.18491）、Achilli et al.（2602.04404） | 理論：speciation time | 中途 | — | H3 的來源；VLA 的 mode 不遵循 τ* = 2/(2+Δ)，從 z 就決定 |
| Kynkäänniemi et al. 2024（limited-interval guidance）（未查） | 只在中段 guidance | 中段 | 否 | 本實驗成本隨 k 上升，最早最便宜，所以 interval 版本無用武之地 |
| ITPS（2411.16627） | MCMC 式 steering frozen diffusion policy 到人指定的 mode | 全鏈 | 否 | C6 renoise + reject 是其簡化版；C6 最自然但晚的 k 翻不動 |
| Feynman-Kac steering（未查） | 中途 particle resampling | 中途 | 否 | 未跑（同上理由） |
| DSRL（未查） | RL 學 pi0 的初始 noise | k = 0 | 要 | 本實驗說明為何可行：mode 是 z 的一個線性方向 |
| MOSS（2610.22193） | 訓練時讓 mode 從不同 source 區域出發 | k = 0 | 要 | off-the-shelf 模型已經「線性可分」，MOSS 是把它顯式化 |
| FRS（2606.13675） | 把粗 action 反推成 noise | k = 0 | 否 | 本實驗不需 inversion；R2 = 「把 Δaction 寫進 z」是 FRS 的零成本近似 |
| V-GPS / RoboMonkey（未查） | best-of-N + verifier | 輸出端 | 要 | C4 用完美 verifier，是 best-of-N 的上界 |

## 6. 效度威脅

- **離線開環**：DROID 的 184 張 frame 只看 VLA 的 action chunk，沒有 rollout，所以「in-mode」是分佈上的自然度，不是任務成功率。
- **mode 定義**：2-means + 2 cm 門檻 + gripper 優先，是人為切法。unimodal 對照（硬切）也有 AUC 0.92，表示「可讀」很大部分是 noise → action 近線性，而非多峰結構特有。
- **sampler 差異**：批次引擎與 OpenPI 原生 sampler 在 DROID 差 ≤ 0.034（bf16、batch 1 vs 64），不是 bit-exact。LIBERO 兩個 unimodal state 差 0.29 / 1.42：追查後只出現在單一 noise 的不執行 rows ≥ 10，被執行的 rows 0–9 差 ≤ 0.011（§4.2）。
- **樣本數**：pi0-DROID 只有 4 個 rare state、R3 只有 7 個 gripper state；pi0-LIBERO 多峰只有 13 個（5 %）。
- **R3 的 leakage**：dev 內 leave-one-out 是留一個 state，同一 episode 的其他 frame 可能在 pool 裡；test 上方向只來自 dev episode（§4.2）。
- **best-of-N 用完美 verifier**：實際上需要一個 mode 分類器；這對 best-of-N 和 CTMS 一樣（CTMS 也用 label 判定成功、選 α）。
- **推動大小**：α 以「標準化 80 維空間的長度」計，R3 在稀有 mode 有時要 α = 4–8，等於 gripper 欄的 10 個 noise 各偏 1–2.5σ；R3 沒有量推完的 z 的 typicality（E3 的 probe push 有量：輸入 Mahalanobis 比 1.00），單一欄位的偏移原則上可被偵測。

## 7. 下一步最值得做的 3 個實驗

1. **閉環 rollout（LIBERO）**：用 R3 的共用 gripper 方向 / R2 的「Δaction 寫進 z」在 libero_90 task 46 / 58 選 grasp mode，量任務成功率與 action residual 比較（目前只有開環分佈指標）。
2. **motion mode 的共用方向**：R1 顯示 motion mode 主要在 joint 1 的 noise 欄；測試「依語言 / 目標方向決定 noise 欄的偏移」是否跨 state 通用（等於一個零訓練的 mode 介面），比較 DSRL / MOSS 式學習方法。
3. **為什麼 noise 上的推動比較自然**：量 decoder 在 z 上的 Jacobian 對「mode 內」vs「mode 間」方向的增益（`jacobian` 的延伸），檢驗「decoder 把 off-manifold 的推動投影回 mode manifold」的機制，並找出 action residual 何時會跟 noise push 一樣好。
