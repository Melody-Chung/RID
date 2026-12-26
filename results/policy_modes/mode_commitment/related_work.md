## 與相關工作的比較

沒有借用任何外部 repo 的程式碼；所有方法（probe、χ、steering arm、renoise）都在 `experiments/policy_modes/mode_commitment/` 自己實作。標「已查」= 今晚用 web search 確認過存在與內容摘要；「未查」= 只沿用 prompt 提供的資訊，請自行核對。

| 工作 | steer 什麼 | 在 denoising 鏈的哪裡 | 需要訓練？ | 與 CTMS / 本實驗的關係 |
|---|---|---|---|---|
| Biroli, Bonnaire, De Bortoli, Mézard, *Dynamical regimes of diffusion models*, Nat. Commun. 2024（arXiv 2402.18491，已查） | 理論：speciation time t_S 由資料相關矩陣的頻譜決定 | 中途（speciation）| — | H3 的理論來源。本實驗的 VLA 在固定觀測下的 action 分佈幾乎都是「一大群 + 小偏移」，兩 mode 在 normalized 單位相距不遠，理論預測 commitment 在中後段；實測是 z 的線性投影從一開始就決定 mode（見 H2/H3） |
| Achilli, Benedetti, Biroli, Mézard, *Theory of speciation transitions in diffusion models with general class structure*, arXiv 2602.04404（已查） | 理論：一般 class 結構，連續多個 speciation time | 中途 | — | 同上；本實驗沒有看到多階段 commitment |
| Kynkäänniemi et al., *Applying guidance in a limited interval improves sample and distribution quality*, NeurIPS 2024（未查） | guidance 只在中段 noise level 施加 | 中段 interval | 否 | interval-guidance revision 的依據。本實驗的推動成本隨 k 單調上升，最早的 k 最便宜，所以沒有跑 interval 版本 |
| Wang et al., *Inference-Time Policy Steering through Human Interactions* (ITPS), ICRA 2025（arXiv 2411.16627，已查） | 以 stochastic sampling（MCMC 式）把 frozen diffusion policy 拉向人類指定的 mode | 整條鏈（每步 guidance + renoise） | 否 | arm C6（renoise + reject）是它的簡化版：SDEdit 到 t_k 再拒絕取樣 |
| Du & Song, *DynaGuide*, NeurIPS 2025（未查） | 外部 dynamics model 的 guidance | 每步 | 要訓練 dynamics model | 可增強少見行為；與 H5 的「稀有 mode」同一目標 |
| Singhal et al., *Feynman-Kac steering*, ICML 2025（未查） | 中途 particle resampling | 中途多步 | 否 | FK particle filter revision 的依據；未跑（同上理由） |
| Wagenmaker et al., *DSRL*, CoRL 2025（未查） | 用 RL 學 pi0 的初始 noise | k = 0 | 要訓練 noise actor | k = 0 steering baseline。本實驗發現 k = 0 的 mode 選擇是一個線性方向，這解釋了為什麼 DSRL 在 noise 上學得動 |
| Ma et al., *MOSS: Mode-Oriented Source Shaping for Robot Flow Matching Policies*, arXiv 2610.22193（已查） | 訓練時讓不同 mode 從不同 source 區域出發 | k = 0（source） | 要 | CTMS 的 train-time 對應。本實驗顯示 off-the-shelf pi0/pi0.5 的 source 已經是「線性可分但纏在一起」（N = 512 才看得到），MOSS 是把它變成顯式 |
| Flow Reversal Steering, arXiv 2606.13675（已查） | 把粗略 action 反推成 noise | k = 0（inversion） | 否 | `flow_inversion` to `prompt_steering` 用的 FRS；本實驗不需要 inversion |
| Lee et al., ε̃（arXiv 2611.33816）；Liu et al., LoRN（arXiv 2611.23628）；Dai et al., LeaP（arXiv 2606.17408）（未查：今晚的搜尋沒有找到這三篇，請核對是否存在） | noise 的時間平均 / norm band / 可學 source prior | k = 0 | LeaP 要 | 都在 k = 0 動 noise；本實驗的 C1 z-push 與它們同一位置 |
| Nakamoto et al., V-GPS, CoRL 2024；Kwok et al., RoboMonkey, CoRL 2025（未查） | best-of-N + value / verifier | 輸出端 | 要訓練 verifier | C4 best-of-N 的強化版；本實驗的 C4 用「已知 mode 標籤」當完美 verifier，是 best-of-N 的上界 |
