# Flow-MBPO 與原始 MBPO 執行指南（Stage‑1）

以下流程說明如何依照 `docs/poc_master_plan.md` 在 `mbpo_pytorch` 專案中完成基準驗證與 Flow‑MBPO（CFM）比較。指令皆以專案根目錄 `/home/.../Projects/Flow-MBPO` 為假設位置，請依實際環境調整。

## 1. 環境準備
- 安裝 MuJoCo（1.5 或 2.0）與對應的 Mujoco/PyBullet 依賴，並設定 `LD_LIBRARY_PATH`、`MUJOCO_PY_MUJOCO_PATH` 等環境變數。
- 建議使用 Conda 或 venv 建立 Python 3.8+ 虛擬環境，並於環境中安裝必要套件：
  ```bash
  pip install -r requirements.txt  # 若無 requirements，可依 README.md 安裝 gym, mujoco-py, torch 等
  ```
- 以 `pip install -e .` 方式安裝本專案（可選）；確保 `mbpo_pytorch` 可以被 Python 匯入。

## 2. 基準驗證流程（BNN Ensemble, L=1）
此階段確認原始高斯 BNN 模型在 `Hopper-v4` 與 `Walker2d-v4`（或 v2，視你的 MuJoCo 後端而定）上表現符合預期，並進行輕量超參數掃描。

1. **固定設定**：
   - `--rollout_min_length 1 --rollout_max_length 1`（Stage‑1 要求）。
   - `--model_type pytorch`（PyTorch 版本 BNN）。
   - `--num_epoch` 依需求（建議 ≥ 300），`--seed {0..4}` 五個隨機種子。

2. **單次驗證範例**：
   ```bash
   python mbpo_pytorch/main_mbpo.py \
     --env_name Hopper-v4 \
     --model_type pytorch \
     --rollout_min_length 1 --rollout_max_length 1 \
     --num_epoch 300 --seed 0
   ```

3. **輕量網格搜尋**（學習率 × 權重衰減）：
   ```bash
   for env in Hopper-v4 Walker2d-v4; do
     for lr in 0.001 0.0003; do
       for wd in 0 1e-5 1e-4; do
         python mbpo_pytorch/main_mbpo.py \
           --env_name ${env} \
           --model_type pytorch \
           --rollout_min_length 1 --rollout_max_length 1 \
           --model_lr ${lr} \
           --model_weight_decay ${wd} \
           --num_epoch 300 --seed 0 \
           --use_decay True
       done
     done
   done
   ```
   - `--model_lr` 為 BNN 動態模型的 Adam 學習率。
   - `--model_weight_decay` 會覆寫各層的 L2 權重衰減，可設定為 0 表示無衰減。
   - 將上述最合適的設定（依 held-out 模型誤差、前 300k steps AUC）固定下來，再對 5 個種子重跑以產生最終基準。

4. **資料保存**：建議利用 `tee` 或 `> logs/...` 儲存 stdout；必要時可擴充程式將統計資料寫入檔案。

## 3. Flow‑MBPO（CFM）Stage‑1 執行步驟
1. **共用設定**：沿用基準最佳化後的 SAC / Replay 超參數與 `--rollout_min_length 1 --rollout_max_length 1`。
2. **基本指令**：
   ```bash
   python mbpo_pytorch/main_mbpo.py \
     --env_name Hopper-v4 \
     --model_type cfm \
     --rollout_min_length 1 --rollout_max_length 1 \
     --num_epoch 300 --seed 0
   ```
3. **多種子跑法**（建議與 baseline 相同的種子集合）：
   ```bash
   for seed in 0 1 2 3 4; do
     python mbpo_pytorch/main_mbpo.py \
       --env_name Hopper-v4 \
       --model_type cfm \
       --rollout_min_length 1 --rollout_max_length 1 \
       --cfm_integrator_steps 2 \
       --cfm_mc_samples 1 \
       --cfm_min_variance 1e-4 \
       --num_epoch 300 --seed ${seed}
   done
   ```
   - `--cfm_integrator_steps` 控制 Δs 生成的 Euler 積分步數（Stage‑1 推薦為 2）。
   - `--cfm_mc_samples` 調整 Monte Carlo 次數，預設為 1（若需更平滑的方差估計可改為 4）。
   - `--cfm_min_variance` 為 CFM 回傳的最小對角方差，避免數值問題。

4. **Walker2d-v4**、其他環境依照相同步驟執行。

## 4. 指標與資料整理
- **回報（Return)**：依 `stdout` 或自訂 logging，記錄每個 epoch 的平均回報並計算 AUC(0–300k)。
- **模型誤差**：
  - Stage‑1 可在重訓後（`train_predict_model`）以 `predict_env.model.predict` 取得 1-step 預測並計算 Δs NRMSE。若需 5-step rollout，可透過 `predict_env.step` 疊 5 次並與真實序列比較。
  - 建議將誤差計算整理成 Python 筆記本或腳本（輸入：重播緩衝中的資料樣本）。
- **成本/效率**：
  - 目前 `main_mbpo.py` 會記錄 `train_predict_model` 與 `rollout_model` 的耗時（可再加強至 CSV/JSON）。
  - 比對 `model_samples_per_sec`、達到固定回報所需牆時計時等資訊。

## 5. 視覺化與彙整
- 可使用 `mbpo_pytorch/make_plot.py` 繪製 `returns.npy` 等結果，或撰寫自訂腳本統整 BNN 與 CFM 的平均曲線、信賴區間。
- 請在報告中同時呈現：
  1. 平均回報曲線與 95% CI。
  2. 1-step NRMSE、5-step rollout RMSE（若可）。
  3. 模型訓練時間與 rollout throughput。
  4. 時間/樣本效率比較（CFM vs BNN）。

## 6. Stage‑2（L>1）預備建議（選擇性）
- 完成 Stage‑1 後，可逐步提升 `--rollout_max_length` 到 5、15，並同步調整 BNN 與 CFM。
- 若需要信任機制，可在兩者同時加入一致的 horizon schedule，再評估長視野下的穩定性與樣本效率。
- Stage‑2 指標延續 Stage‑1，再增加「不同 horizon 下的性能衰減曲線」。

依上述流程執行即可完整對應 PoC Master Plan Stage‑1 的要求，並為後續 Stage‑2 做好基準準備。
