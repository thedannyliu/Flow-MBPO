# PoC Master Plan: Flow-Matching vs. BNN for MBPO (Revised)

## 1. 總體評價與核心問題 (Overall Assessment & Core Problems)

原始計畫 (`poc_master_plan.md`) 在細節上非常出色，定義了清晰的指標、環境和超參數。然而，它在核心實驗方法上存在致命缺陷，將導致 PoC 的結論缺乏科學說服力。

**核心問題如下：**

1.  **致命缺陷：重造輪子 (Reinventing the Wheel)，引入過多混淆變量。**
    *   **問題**：計畫提議建立一個全新的 `flow_mbpo_poc` 框架。這意味著 PoC 將比較 **(新框架 + CFM 模型) vs. (舊框架 `mbpo_pytorch` + BNN 模型)**。
    *   **後果**：實驗結果的任何差異都可能來自兩個框架的實現差異，而不是動態模型本身。**這會讓所有結論都站不住腳。**

2.  **基準不純：對比的「高斯模型」與原始 `mbpo_pytorch` 實現不符。**
    *   **問題**：計畫中描述的新高斯模型與 `mbpo_pytorch` 中經過驗證的 `EnsembleModel` 在架構和超參數上不一致。
    *   **後果**：這不是一場公平的對決，削弱了結論的價值。

3.  **變量控制失敗：數據歸一化策略不一致。**
    *   **問題**：計畫提議的「暖機後凍結」策略與 `mbpo_pytorch` 的「每次重新擬合」策略不同。
    *   **後果**：性能差異可能僅來自於歸一化策略，而非模型本身。

## 2. 修正後的核心原則 (Revised Core Principles)

為確保實驗結果的科學嚴謹性，必須遵循以下原則：

*   **單一變量原則 (Single Variable Principle)**：實驗中 **唯一** 的變量必須是動態模型（CFM vs. BNN）。所有其他組件（SAC 算法、訓練迴圈、Replay Buffer、數據歸一化、超參數）必須 **完全相同**。
*   **重用現有框架 (Reuse Existing Framework)**：**放棄 `flow_mbpo_poc`**。所有實驗都必須在現有的、穩定的 `mbpo_pytorch` 框架內進行修改和擴充。我們的目標是 **「整合，而非重建」**。

## 3. 具體執行計畫 (Actionable Plan)

### Phase 1: 整合 CFM 模型至 `mbpo_pytorch` 框架

**目標**：將 CFM 模型作為一個可選項無縫整合進現有 `mbpo_pytorch` 程式碼。

1.  **修改主迴圈** (`mbpo_pytorch/main_mbpo.py`):
    *   在 `readParser()` 中增加一個新的 command-line 參數 `--model_type`，可選項為 `'bnn'` (預設) 和 `'cfm'`。
    *   在 `main()` 函數中，根據 `--model_type` 參數來實例化對應的動態模型。

2.  **創建 CFM 模型文件** (`mbpo_pytorch/cfm_model.py`):
    *   將 `flow_mbpo_poc/models/cfm_dynamics.py` 的邏輯移植到這個新文件中。
    *   將其封裝成一個 `CFMDynamicsModel` 類，並使其擁有與 `mbpo_pytorch/model.py` 中 `EnsembleDynamicsModel` **完全相同的公開接口**。這至少包括：
        *   `__init__(...)`
        *   `train(inputs, labels, ...)`: 訓練模型的函數。
        *   `predict(inputs, ...)`: 預測下一個狀態和獎勵的函數。

3.  **修改預測環境** (`mbpo_pytorch/predict_env.py`):
    *   在 `PredictEnv.step()` 函數中，增加一個邏輯分支。
    *   如果 `model_type` 是 `'bnn'`，則執行原始的預測邏輯。
    *   如果 `model_type` 是 `'cfm'`，則調用 CFM 模型的 `predict` 方法（內部會使用 ODE solver 進行採樣）。確保返回的數據格式與 BNN 版本一致。

### Phase 2: 確保公平的實驗基準

**目標**：統一所有可能影響實驗結果的混淆變量。

1.  **統一歸一化策略**:
    *   在 `mbpo_pytorch/model.py` 和 `mbpo_pytorch/cfm_model.py` 中都實現 **相同的** 歸一化邏輯。
    *   **推薦策略**：採用原始計畫中提出的「暖機後凍結」策略，因為它更合理。在 `train_predict_model` 函數中實現此邏輯：僅在暖機階段結束時擬合 `StandardScaler`，之後凍結。**確保 BNN 和 CFM 都使用這個新邏輯。**

2.  **統一獎勵模型**:
    *   在兩個模型中都使用 **學習的獎勵模型**，與 `mbpo_pytorch` 的原始實現保持一致。移除 `exact` 獎勵模式的選項，以簡化 PoC 的核心比較。

3.  **統一超參數**:
    *   所有共享的組件（如 SAC、Replay Buffer、訓練頻率）的超參數嚴格遵循 `mbpo_pytorch` 的設定。
    *   BNN 模型使用 `mbpo_pytorch` 的原始架構 (`pred_hidden_size=200`, 4層)。
    *   CFM 模型的網路架構可以遵循原始計畫的提議 (`hidden_size=256`, 3層)，因為這是模型本身的創新部分。

### Phase 3: 執行嚴格的對比實驗

**目標**：在統一的框架下，量化比較兩種模型的性能和成本。

1.  **實驗環境**:
    *   `Hopper-v2`, `Walker2d-v2` (與 `mbpo_pytorch` 的 `results` 目錄對應)。

2.  **核心評估指標**:
    *   **Sample Efficiency**: `Average Return` vs. `Environment Steps` 的學習曲線。
    *   **Asymptotic Performance**: 最終收斂的性能。
    *   **Model Fidelity**: 1-step 和 5-step 的預測誤差 (RMSE)。
    *   **關鍵成本指標**:
        *   **模型訓練耗時 (Wall-clock time for model training)**：訓練相同步數下的時間。
        *   **模型採樣耗時 (Wall-clock time for model sampling)**：在 `rollout_model` 步驟中，生成相同數量樣本所需的時間。**預計 CFM 會顯著更慢，必須量化這一點。**

3.  **執行命令**:
    *   **跑 BNN 基準**:
        ```bash
        python mbpo_pytorch/main_mbpo.py --env_name Hopper-v2 --model_type bnn
        ```
    *   **跑 CFM 實驗**:
        ```bash
        python mbpo_pytorch/main_mbpo.py --env_name Hopper-v2 --model_type cfm
        ```

## 4. 結論

遵循這份修正後的計畫，你將能夠進行一場公平、嚴謹的科學比較。實驗結果將直接反映 CFM 模型相對於傳統 BNN 在 MBPO 框架下的真實優劣和權衡，其結論將是可信且有力的。

## 5. 額外疑問
這些是我認為會從根本上動搖實驗結論有效性的問題。

1. 固定 rollout_horizon L=1：這不是 MBPO，這是 Dyna
問題核心：原始 MBPO 論文及其成功的關鍵，在於它能夠利用模型進行長遠期的推演 (long-horizon rollouts)，並透過基於不確定性的動態視野 (uncertainty-based dynamic horizon) 來決定何時停止推演，以避免模型誤差的累積（"catastrophic forgetting" in model-based RL）。這是 MBPO 演算法 sample efficiency 的主要來源。

計畫的缺陷：將 horizon 固定為 L=1，意味著模型只被用來生成「一步」的虛擬資料。這完全移除了 MBPO 的核心優勢，將其退化成了一個類似於 Dyna 的單步 data augmentation 框架。

一針見血的結論：這個實驗設計無法驗證 CFM 模型是否能在長視野推演中保持高保真度，而這恰恰是評估一個世界模型（World Model）在 MBPO 框架下優劣的最重要標準。如果 CFM 只是在單步預測上略勝一籌，但在 L>1 時誤差累積速度比高斯模型更快，那麼它在真正的 MBPO 框架下反而可能表現更差。這個 PoC 完全忽略了這個風險。

2. 對獎勵函數 (Reward Function) 處理的模糊性與不公平性
問題核心：計畫中提到 reward head 有 exact 和 learned 兩種模式，並要求為 baseline 和 CFM 選擇一種並保持一致。

計畫的缺陷：

exact 模式是作弊：在真實世界中，你無法在一個想像出來的 (s, a, s_next) transition 上呼叫一個「精確的」環境獎勵函數。MBPO 的精神是學習整個環境的動態，包含獎勵函數。使用 exact reward 是一個巨大的資訊洩漏，它會讓世界模型的任務變得異常簡單，因為 SAC 代理可以從模型數據中獲得真實的獎勵訊號。原始 MBPO 論文是學習獎勵函數的。

不公平的比較點：如果選擇了 learned 模式，計畫中對獎勵模型的設計過於簡單（一個獨立的 MLP）。CFM 的優勢在於捕捉複雜分佈，Δs 的分佈很可能與 r 的分佈是相關的。一個更合理的設計應該是讓獎勵模型的預測也基於 CFM 模型的某些內部狀態，或者至少要和 Δs 的預測聯合學習。目前的设计讓兩個模型在獎"勵預測上處於同一個（可能都很差的）水平，無法體現 Flow Model 在聯合分佈建模上的潛在優勢。