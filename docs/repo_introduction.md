## FPO 專案完整介紹（Flow Matching Policy Gradients）

本文件詳細說明此 repo 的用途、整體結構、各子模組的功能與差異，以及如何安裝環境、執行訓練與評估、如何重現與進行可視化，讓讀者能一眼看懂並快速上手。內容涵蓋 `gridworld`（PyTorch）、`playground`（JAX/DeepMind Control Suite/Brax）與 `phc`（Perpetual Humanoid Control, 以 Isaac Gym 為基礎）三個實作分支。

---

### 這個 repo 是做什麼的？

- **主題**：實作 Flow Policy Optimization（簡稱 FPO），一種基於 flow matching 的強化學習演算法，特別適用於連續動作空間的政策學習。
- **目標**：
  - 提供可重現的 FPO 實驗設定與基線（含 PPO）。
  - 在不同平台/場景驗證 FPO：
    - `gridworld`：教學/研究友善的小型實驗場域（PyTorch 實作）。
    - `playground`：在 DeepMind Control Suite（Brax/MuJoCo Playground）上的 JAX 實作，支援高效能加速。
    - `phc`：以 Isaac Gym 為基礎的人形（humanoid）控制任務，結合 Puffer PHC 的生態系。


---

### 專案總覽

專案根目錄重點：

- `flow_mpo/README.md`：總覽、各子模組來源與鳴謝。
- `flow_mpo/gridworld/`：PyTorch 版本的 FPO/PPO，小型 GridWorld 環境與可視化工具。
- `flow_mpo/playground/`：JAX + MuJoCo Playground（Brax）版本的 FPO/PPO，含 CLI 與 Notebook。
- `flow_mpo/phc/`：PHC（Perpetual Humanoid Control）版本，使用 Isaac Gym 與 Puffer 生態系支援大規模資料收集與訓練。


---

### 子模組一覽與差異

#### 1) GridWorld（PyTorch）

- 位置：`flow_mpo/gridworld/`
- 核心用途：在自訂 GridWorld 環境上比較 FPO 與 PPO，提供清晰的入門與教學代碼。
- 特色：
  - 入口程式 `main.py` 提供 `--mode train|test` 與 `--method fpo|ppo` 兩種演算法切換。
  - `models/` 內含 `ppo.py`、`fpo.py` 與 `diffusion_policy.py`，突出 FPO 與 PPO 在 actor 損失與取樣方式的差異。
  - `utils/gridworld.py` 提供可配置的網格世界（牆、死亡區、目標區、多種預設模式）。
  - 內建可視化：`visualize.py`、`eval_and_visualize_trajectories.py`。
- 依賴安裝：
  - `pip install -r flow_mpo/gridworld/requirements.txt`
- 快速開始：
  - 訓練 FPO：
    ```bash
    cd flow_mpo/gridworld
    python main.py --method fpo
    ```
  - 訓練 PPO：
    ```bash
    python main.py --method ppo
    ```
  - 測試/評估已訓練模型：
    ```bash
    python main.py --mode test --method fpo --actor_model fpo_actor.pth
    # 或
    python main.py --mode test --method ppo --actor_model ppo_actor.pth
    ```
  - 可視化：
    ```bash
    # 策略動作分佈視覺化
    python visualize.py --method fpo

    # 特定狀態視覺化
    python visualize.py --method fpo --specific_state

    # 評估並輸出軌跡，再進行視覺化
    python eval_and_visualize_trajectories.py --method fpo --actor_model MODEL_PATH
    # 直接以現有輸出（pkl）進行視覺化
    python eval_and_visualize_trajectories.py --visualize-only --input OUTPUT.pkl
    ```
- W&B 記錄：`main.py` 會依 `--method` 與超參數組合建立 `run_name`，並透過 `wandb.init(project="fpo-diffusion-grid", ...)` 進行上傳。


#### 2) Playground（JAX + MuJoCo Playground/Brax）

- 位置：`flow_mpo/playground/`
- 核心用途：在 DM Control Suite 環境中，以 JAX 實現 FPO 與 PPO；可透過 CLI 或 Notebook 操作。
- 結構重點：
  - `src/flow_policy/`：包含 `fpo.py`、`ppo.py`、`networks.py`、`rollouts.py`、`math_utils.py` 等核心演算法與網路結構。
  - `scripts/train_fpo.py`、`scripts/train_ppo.py`：命令列訓練腳本，使用 `tyro` 自動產生 CLI。
  - `train_fpo.ipynb`、`train_ppo.ipynb`：互動式 Notebook 範例。
  - `pyproject.toml`：封裝/依賴管理（建議以 `pip install -e .` 安裝）。
- 安裝與設定：
  1. 安裝對應 CUDA 的 JAX（示例）：
     ```bash
     pip install "jax[cuda12]==0.7.0"
     ```
  2. 安裝此套件（建議可編輯模式）：
     ```bash
     cd flow_mpo/playground
     pip install -e .
     ```
  3. 檢視 CLI 參數：
     ```bash
     python scripts/train_fpo.py --help
     python scripts/train_ppo.py --help
     ```
- 訓練指令範例：
  ```bash
  # FPO 訓練
  python scripts/train_fpo.py \
    --env-name cheetah_run \
    --wandb-entity <your_wandb_entity> \
    --wandb-project <your_project> \
    --exp-name exp1

  # PPO 訓練
  python scripts/train_ppo.py \
    --env-name cheetah_run \
    --wandb-entity <your_wandb_entity> \
    --wandb-project <your_project> \
    --exp-name exp1
  ```
- 訓練流程摘要：
  - 透過 `mujoco_playground.registry` 載入環境與預設設定；
  - 以 `FpoState.init(...)` 或 `PpoState.init(...)` 建立 agent 狀態；
  - 使用 `BatchedRolloutState` 進行 rollout 與收集 transition；
  - agent `training_step(...)` 更新；
  - 週期性以 `rollouts.eval_policy(...)` 評估並記錄至 W&B。


#### 3) PHC（Humanoid Control with Isaac Gym）

- 位置：`flow_mpo/phc/`
- 核心用途：在 Isaac Gym 上訓練 humanoid 追蹤動作的 FPO 政策，並與 Gaussian 策略做比較與可視化。
- 依賴與前置：
  - 建議使用 `pixi` 管理環境（`pixi shell`），安裝 `viser`、`open3d`、`torchdiffeq`。
  - 需手動安裝 NVIDIA Isaac Gym（到官方網站下載，並在虛擬環境 `pip install -e .`）。
  - 可選 `gymtorch` 建置（`pixi run build_gymtorch`）。
  - 測試依賴：`pixi run test_deps`。
  - 準備 SMPL 參數（`SMPL_NEUTRAL.pkl`/`SMPL_MALE.pkl`/`SMPL_FEMALE.pkl`）。
- 資料前處理：
  ```bash
  # AMASS 轉換
  python scripts/convert_amass_data.py
  # 檢視動作資料
  python scripts/vis_motion_mj.py
  ```
- 訓練 FPO：
  ```bash
  python scripts/train.py --config configs/fpo_hand.ini -m ./amass/amass_train_11313_upright.pkl --track
  ```
  - `configs/` 提供多個設定（`fpo.ini`、`fpo_hand.ini`、`fpo_root.ini` 與 Gaussian baseline 對照設定）。
  - `--track` 會啟用 W&B 紀錄；腳本內會以 `wandb.init(...)` 以 `wandb_name + timestamp + uuid` 生成實驗 ID。
- 模型比較與可視化（FPO vs Gaussian）：
  ```bash
  python scripts/visualize_from_two_checkpoints.py \
    --config1 configs/fpo_hand.ini \
    --config2 configs/gaussian_baseline_hand.ini \
    --checkpoint-path1 experiments/fpo_hand-0923_0622-849d810a/model_009500.pt \
    --checkpoint-path2 experiments/gaussian_baseline_hand-0923_0622-c7575bb4/model_009500.pt \
    -m ./amass/amass_train_11313_upright.pkl
  ```
- 設定檔關鍵欄位（以 `configs/fpo.ini` 為例）：
  - `[base]`：`policy_name = FlowMatchingPolicy`、`flow_matching = True` 啟用 FPO。
  - `[policy]`：`parameterization = data|velocity`、`solver_step_size`、`perturb_action_std`、`sample_t_strategy = lognormal|uniform`、條件追蹤（`hand_track`/`root_track`）。
  - `[train]`：`total_timesteps`、`batch_size`、`minibatch_size`、`learning_rate`、`update_epochs`、`gae_lambda`、`gamma`、`clip_coef`、`vf_coef`、`max_grad_norm` 等；含學習率衰減 `lr_decay_*`。
  - `[sweep]`：可用 CARBS 進行 W&B 參數搜尋（`scripts/train.py` 內 `sweep_carbs`）。


---

### 如何選擇分支來跑實驗？

- **教學/快速驗證演算法邏輯**：選 `gridworld`。依賴少、迭代快、可視化簡單。
- **需要高效能、在 DM Control Suite 上評測**：選 `playground`（JAX + Brax）。適合做更大規模或 GPU 加速的研究。
- **人形控制與實際物理模擬（Isaac Gym）**：選 `phc`。需較多安裝與資料準備，但能驗證在複雜 humanoid 任務下的效能。


---

### 常見工作流程範例

1) 在 GridWorld 上跑一個最小 FPO 實驗並看訓練曲線：
```bash
cd flow_mpo/gridworld
pip install -r requirements.txt
python main.py --method fpo  # 預設會開啟 render 與 W&B 紀錄
```

2) 在 Playground（JAX）上訓練 CheetahRun：
```bash
cd flow_mpo/playground
pip install -e .
pip install "jax[cuda12]==0.7.0"
python scripts/train_fpo.py --env-name cheetah_run --wandb-entity <ENTITY> --wandb-project <PROJECT>
```

3) 在 PHC 上進行 humanoid FPO 訓練與可視化：
```bash
cd flow_mpo/phc
pixi shell
pip install viser open3d torchdiffeq
# 安裝 Isaac Gym（依官方步驟）
python scripts/train.py --config configs/fpo_hand.ini -m ./amass/amass_train_11313_upright.pkl --track

# 模型比較視覺化
python scripts/visualize_from_two_checkpoints.py \
  --config1 configs/fpo_hand.ini \
  --config2 configs/gaussian_baseline_hand.ini \
  --checkpoint-path1 <ckpt1.pt> \
  --checkpoint-path2 <ckpt2.pt> \
  -m ./amass/amass_train_11313_upright.pkl
```


---

### FPO 與 PPO 在此 repo 中的實作重點（導覽）

- `gridworld`：
  - `models/fpo.py`：繼承 `PPO` 並修改 actor 更新，將 `likelihood ratio` 替換為條件 flow matching 損失差；
  - `models/diffusion_policy.py`：政策為擴散/流模型，`sample_action_with_info` 會採樣 `(epsilon, t)` 並預先計算 CFM loss；
  - `main.py`：以 `--method` 切換 FPO/PPO，`--mode` 切換 train/test，並建立 W&B 實驗命名。

- `playground`（JAX）：
  - `src/flow_policy/fpo.py`、`ppo.py`：以 dataclass/state 形式封裝 agent 與訓練步驟；
  - `scripts/train_fpo.py`、`scripts/train_ppo.py`：透過 `tyro` 產生 CLI，W&B 設定在 `wandb.init(...)`；
  - `rollouts.py`：批次蒐集 transition；`networks.py`：JAX 網路結構。

- `phc`：
  - `scripts/train.py`：讀取 `configs/*.ini`，用 Puffer 生態系（`pufferlib`, `puffer_phc`）建立環境與 policy；
  - `FlowMatchingPolicy` 由 `puffer_phc.flow_matching_utils.policy` 提供，使 FPO 能以「drop-in replacement」方式插入；
  - 內建評估與結果彙整（`EvalStats`），支援週期性評估、記錄與 CARBS 超參數搜尋。


---

### 實驗記錄與可重現性

- 全域皆廣泛使用 `wandb` 做實驗記錄（`gridworld/main.py`、`playground/scripts/train_*.py`、`phc/scripts/train.py`）。
- 建議：
  - 以固定亂數種子（`seed`）與固定環境版本，確保結果可重現；
  - 在 PR/實驗中保存 `config` 與 `commit hash`；
  - 以雲端 Artifact 或本地 `experiments/` 目錄對 checkpoint 版本化。


---

### 故障排除（Troubleshooting）

- 安裝相關：
  - `gridworld`：多為純 Python 依賴；若 `matplotlib` 或 `pygame` 顯示問題，請檢查系統的 GUI/後端設定。
  - `playground`：JAX 與 CUDA 版本需對應；若遇到 XLA/CUDA 錯誤，請先以 CPU 跑通，再升級到對應 CUDA/JAX 版本。
  - `phc`：Isaac Gym 安裝最易踩雷，請嚴格遵循官方與此處 README，並確認驅動、CUDA、Python 版本相容。

- 訓練不收斂：
  - 檢查學習率、批次大小、`num_envs`、`solver_step_size`、`perturb_action_std` 等超參數；
  - 對 `phc` 可先用較短 `total_timesteps` 做 smoke test；
  - 對 `playground` 調整 `iterations_per_env` 與 `episode_length`，並檢視 eval 指標。

- 可視化與評估：
  - `gridworld` 的 `eval_and_visualize_trajectories.py` 會輸出 `.pkl`，用 `--visualize-only` 可重複視覺化；
  - `phc` 的 `visualize_from_two_checkpoints.py` 可並列比較兩個 checkpoint。


---

### 參考與鳴謝

- Flow Matching Policy Gradients：論文與部落格（請見根目錄 `flow_mpo/README.md` 中的連結）。
- Eric Yu 的 PPO GridWorld 專案：作為 `gridworld` 的基礎實作。
- MuJoCo Playground 與 Brax：`playground` 的環境與 PPO 參考實作。
- Puffer PHC、生態系與 Isaac Gym：`phc` 的環境與工具基礎。


---

如需更深入的 API 與程式碼導覽，建議從以下檔案開始：

- `flow_mpo/gridworld/main.py`、`models/fpo.py`、`models/diffusion_policy.py`
- `flow_mpo/playground/scripts/train_fpo.py`、`src/flow_policy/fpo.py`、`src/flow_policy/rollouts.py`
- `flow_mpo/phc/scripts/train.py`、`configs/fpo*.ini`


---

## 概念到程式碼的完整對照（Why 與 How）

以下先用直觀的觀點說明 FPO 的核心想法，再逐一對照到三個子模組的實作處：

### FPO 的直覺（Why）

- **為何不是直接學 `π(a|s)`？**
  - 在連續動作空間中，傳統策略（例如 Gaussian policy）用一個分佈去擬合複雜且多峰的行為，可能欠擬合或導致更新不穩。
  - FPO 採用「flow matching」視角：把「從雜訊到動作」的轉換路徑（例如反向去噪鏈）學好，等同學到一個能產生高回報動作的生成過程。

- **核心概念**：
  - 把動作生成當成一條隨時間（t）演進的軌跡 `x_t`，從雜訊 `ε`（t=1）逐步演進到最終動作 `x_0`（t=0）。
  - 策略網路預測在每個時間 `t` 下的反向「速度」（velocity）或對應的重建量，讓 `x_t` 穩定地走向好動作。
  - FPO 將 PPO 的「機率比值」替換為「flow matching 損失差」的指數，形成穩定的 surrogate 目標。

### FPO 的數學到程式碼（How）

- 在訓練中，每個狀態-動作樣本會抽 `N` 對 `(ε, t)`：
  - 在 `gridworld` 中由 `DiffusionPolicy.sample_action_with_info` 產生 `eps_sample` 與 `t`，並計算 `initial_cfm_loss`。
  - 在 `playground` 中由 `FpoState.sample_action` 產生並回傳 `FpoActionInfo{loss_eps, loss_t, initial_cfm_loss}`。
- 更新策略時：
  - 重新用目前參數計算 `cfm_loss`，與初始的 `initial_cfm_loss` 相比，得到差值（舊 − 新）。
  - 取指數即為 `ρ_s = exp(initial - current)`，它扮演 PPO 中 `π/π_old` 的角色。
  - 套用 PPO clipping 得到 `min(ρ_s A, clip(ρ_s) A)` 作為策略 surrogate loss。

這對應到以下檔案：

- `flow_mpo/gridworld/models/diffusion_policy.py`
  - `compute_cfm_loss(state_norm, x1, eps, t)` 中：
    - 建立 `x_t = (1-t)*ε + t*x1`；
    - 把 `state_norm, x_t, t` 串接進網路，預測 `velocity_pred`；
    - 以 MSE 對齊目標 `x1 - ε`（或其等價重建）得到 per-sample CFM loss。
  - `sample_action_with_info`：
    - 執行 Euler 反向去噪獲得 `x_t_path` 與最終 `x1`（動作）；
    - 採樣 `N` 組 `(ε, t)`，在當下策略下計算 `initial_cfm_loss` 作為「舊」值。
- `flow_mpo/gridworld/models/fpo.py`
  - 在 `learn()` 的 minibatch 迴圈中：
    - 將 `mini_infos` 攤平為 `B*N`；
    - 用 `actor.compute_cfm_loss(...)` 重新計算 `cfm_loss`；
    - `cfm_difference = initial - current`，經過 clamp 與（選擇性）平均後計算 `ρ_s = exp(cfm_difference)`；
    - 以 `ρ_s` 取代傳統的 `ratio = π/π_old`，搭配 GAE 優勢 `A_k` 構成 `min(ρ_s A, clip(ρ_s) A)`。
- `flow_mpo/playground/src/flow_policy/fpo.py`
  - `FpoState._compute_cfm_loss`：
    - 以 JAX 向量化批量地建立 `x_t = t*ε + (1-t)*action` 並送入 `networks.flow_mlp_fwd`；
    - 提供兩種監督模式：直接對 `u`（速度）或「輸出 u 但以 ε 做監督」的穩定變體；
  - `FpoState._compute_fpo_loss`：
    - 取得 `initial_cfm_loss` 與新 `cfm_loss` 比較，計算 `ρ_s`；
    - 以 `ρ_s` 與 GAE 優勢構成 PPO 風格的 surrogate，並與 value loss 相加成 `total_loss`；
  - `FpoState.sample_action`：
    - 以 Euler 步進生成整條 `x_t_path` 與最終 `x0`；
    - 回傳 `FpoActionInfo`（或 `DenoisingMdpActionInfo`）給 rollout 與 loss 使用。

### 為什麼這樣有效？（Why it works）

- **穩定的對比**：
  - 傳統策略梯度仰賴對 `π` 的密度比估計；在高度非高斯、多峰的分佈上容易不穩。
  - FPO 用「生成路徑的一致性」來對比「舊 vs 新」：如果新網路能在相同 `(ε,t)` 下更好地把 `x_t` 推向同一個最終動作，`cfm_loss` 就下降，`ρ_s` 就提高，進而強化該動作的優勢貢獻。
- **更好的表示能力**：
  - 透過 flow（或擴散式）參數化，策略能表示複雜的動作分佈。
  - 在 `playground` 的 JAX 版本中，`flow_mlp_fwd` 允許把 `obs_norm`、`x_t` 與 `t-embedding` 一起餵入，強化對時序條件的建模。
- **與 PPO 的兼容**：
  - 保留 PPO 的 GAE、clip 與 value function 設計，使得學習動力學熟悉且穩定；只是把 ratio 的來源換成 flow-based 的相對性評估。

### 模型與訓練細節（What/How exactly）

- `gridworld`（PyTorch）：
  - Actor：`DiffusionPolicy`（繼承 `FeedForwardNN`），以 MLP 估計 `velocity_pred`；
  - Critic：`FeedForwardNN(in_dim=obs_dim, out_dim=1)`；
  - 損失：`policy_loss = PPO-style surrogate with ρ_s` + `critic MSE`；
  - 取樣：每步行為時 `sample_action_with_info` 生成 `x_t_path` 與 `initial_cfm_loss`，儲存在 rollout buffer；
  - 超參數：`num_fpo_samples`（每個狀態-動作的 `(ε,t)` 數量）、`clip`、`n_updates_per_iteration`、`lr`、`max_grad_norm`、`positive_advantage` 等。

- `playground`（JAX）：
  - Actor：`flow_mlp_fwd`（`networks.py`）+ 位置編碼式 `t-embedding`（`embed_timestep`）；
  - Critic：`value_mlp_fwd`；
  - 訓練：`training_step` 會按 `num_updates_per_batch` 對相同 batch 做多次更新；`iterations_per_env` 由配置自動計算；
  - 超參數：`flow_steps`、`n_samples_per_action`、`policy_mlp_output_scale`、`clipping_epsilon`、`num_envs`、`unroll_length`、`num_minibatches`、`num_timesteps`、`gae_lambda` 等；
  - 模式切換：`loss_mode = "fpo" | "denoising_mdp"`，可做 DPPO 式實驗（追蹤整條去噪鏈的似然）。

- `phc`（Isaac Gym）：
  - Policy 建立：`scripts/train.py` 中以 `policy_name = FlowMatchingPolicy` 啟用 FPO；
  - Config：`configs/fpo*.ini` 指定 `flow_matching = True`、`parameterization = data|velocity`、`solver_step_size`、`perturb_action_std`、`sample_t_strategy` 等；
  - 評估：內建 `EvalStats` 聚合 MPJPE、success rate 等指標；
  - Sweep：`sweep_carbs` 以 W&B + CARBS 搜尋超參數（如 `learning_rate`, `gae_lambda`, `update_epochs`, `clip_coef`, `vf_coef`）。

### 使用到的 Benchmarks 與模型

- `gridworld`：自訂 GridWorld（連續動作），用於展示 FPO 與 PPO 在簡化設定下的差異與直觀性。
- `playground`：DeepMind Control Suite 標準任務（例如 `cheetah_run`），透過 MuJoCo Playground/Brax 執行，高效能、可重現；
  - 模型：多層感知器（`networks.mlp_init`）搭配時間嵌入，輸出 flow 速度；
  - 記錄：W&B（訓練/評估頻率由 config 控制）。
- `phc`：Humanoid pose/motion 跟隨任務（Isaac Gym），以 SMPL/AMASS 數據作為條件，衡量 MPJPE、成功率等；
  - 模型：`FlowMatchingPolicy` 作為 PHC 的 policy 包裝器，支援 data/velocity 兩種參數化；
  - 可視化：`visualize_from_two_checkpoints.py` 比較 FPO 與 Gaussian。

### 我該從哪裡開始看程式碼？

- 想理解數學如何落到 loss：
  - `gridworld`: `models/diffusion_policy.py: compute_cfm_loss` 與 `models/fpo.py: learn()`
  - `playground`: `src/flow_policy/fpo.py: _compute_cfm_loss`, `_compute_fpo_loss`, `sample_action`

- 想看訓練 loop 與資料流：
  - `gridworld`: `main.py -> train() -> model.learn()`，`rollout()` 產生 `batch_*` 與 `action_info`
  - `playground`: `scripts/train_fpo.py -> FpoState.init -> rollouts.BatchedRolloutState -> training_step`
  - `phc`: `scripts/train.py` 的 `train()`、`rollout()` 與 `EvalStats`

---

## 小抄（Cheat Sheet）

- **什麼是 `ρ_s`？**
  - 在 PPO 中是 `π/π_old`；在 FPO 中用 `exp(cfm_old - cfm_new)` 近似替代，反映當前模型是否更能把 `(ε,t)` 推向同一個高價值動作。

- **`x_t` 的定義？**
  - 線性內插 `x_t = (1-t) * ε + t * x1`，或等價設定；模型預測讓 `x_t` 往目標方向演進的「速度/重建量」。

- **我需要看論文嗎？**
  - 本文件已涵蓋核心 Why/How 與程式碼落點；若要研究理論細節、收斂性與更多 ablation，建議參考論文與子模組 README 的連結。



