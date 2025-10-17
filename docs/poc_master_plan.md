# Flow-MBPO PoC — Stage 1→2 (Within mbpo_pytorch)

## 0) TL;DR

Swap the MBPO Gaussian ensemble for a Conditional Flow Matching (CFM) residual model of Δs as a drop‑in alternative inside the existing `mbpo_pytorch` codebase. Keep SAC, replay, training loop, logging, and rollout plumbing unchanged.

Stage‑1: Fix rollout horizon to L=1 via arguments only (no trust gates/retries/schedules). Use the same learned reward pathway as the baseline. Start with Hopper-v2 and Walker2d-v2. Compare learning curves, model errors, and wall‑clock.

Stage‑2 (ambition): If Stage‑1 passes, explicitly evaluate whether CFM supports longer, more stable model rollouts than the BNN baseline (L>1) under identical control settings. This is the core value proposition we ultimately care about.

---

## 1) Scope and success criteria

**Environments (as implemented in repo)**

- Hopper-v2 (termination already implemented in `predict_env.py`)
- Walker2d-v2 (termination already implemented in `predict_env.py`)

Optional later (requires termination updates first): HalfCheetah, Ant, v4 suites.

**Core hypothesis**
CFM, by directly modeling the conditional distribution of Δs without a unimodal Gaussian assumption, produces higher‑fidelity simulated trajectories under compounding error. This yields higher‑quality synthetic data for SAC and improves sample efficiency versus the Gaussian BNN ensemble. Predictions:

- At L=1 (Stage‑1), Flow‑MBPO matches or exceeds baseline returns with equal or lower 1‑step Δs error.
- As rollout horizon increases (Stage‑2), CFM degrades more slowly with horizon and enables longer stable rollouts than the BNN baseline at matched retraining schedules, improving AUC and time/steps to target return.

**Stage‑1 pass (any one)**

1. At equal environment steps, Flow‑MBPO (L=1) average return ≥ 5% higher.
2. Higher AUC of the return curve in the first 300k steps.
3. Lower 1‑step NRMSE (Δs) and 5‑step rollout RMSE without worse return.

Seeds {0,1,2,3,4}. Report mean and 95% CI. Evaluate every fixed number of steps; use the codebase’s evaluation cadence if unchanged.

**Cost acceptance (Stage‑1)**
- We accept higher per‑step model rollout cost for CFM due to integration. Accept Flow‑MBPO if it achieves any Stage‑1 pass criterion and either:
  - Time‑to‑baseline‑return is ≤ +20% of BNN, or
  - Time‑to‑X% of baseline AUC (X=100%) is ≤ +20%, or
  - Rollout throughput (samples/sec) is slower by ≤ 2× but sample efficiency (env steps to target return) improves by ≥ 20%.

---

## 1.5) Baseline validation (before comparison)

Goal: ensure the BNN baseline is a strong, well‑tuned reference so conclusions are persuasive.

- Reproduce baseline learning curves on Hopper‑v2 and Walker2d‑v2 using repo defaults; verify median returns and AUC are within expected MBPO ranges for 5 seeds.
- Light retuning grid for the BNN ensemble (keep architecture fixed):
  - `lr ∈ {1e-3, 3e-4}`, `weight_decay ∈ {0, 1e-5, 1e-4}`; keep `num_networks/num_elites` as in repo.
  - Pick the best validation configuration by held‑out model error and early return AUC.
- Sanity checks: identical termination functions, same normalization policy, `L=1`, identical SAC hyperparameters, same evaluation cadence, deterministic seeding across PyTorch/NumPy.
- Lock in the best baseline configuration and freeze it for the CFM comparison.

Artifacts: store baseline config, seeds, returns, AUC, 1‑step/5‑step errors, and cost metrics for later side‑by‑side reporting.

---

## 2) Design constraints (single‑variable change)

- Reuse `mbpo_pytorch` training loop and SAC as‑is; do not create a parallel framework.
- Change only the dynamics model family (BNN vs. CFM). Keep replay, batch sizing, update counts, and rollout generation untouched except setting L=1 via args.
- Keep reward learned (as in baseline labels = [reward, Δs]). No “exact reward” mode in Stage 1 to avoid confounds.

---

## 3) Minimal integration plan (files and APIs)

- `mbpo_pytorch/main_mbpo.py` (b/mbpo_pytorch/main_mbpo.py#L88)
  - Ensure `--model_type` supports: `pytorch` (current BNN), `tensorflow` (existing TF path), and new `cfm`.
  - Instantiate `CFMEnsembleModel` when `--model_type cfm`.
  - Fix rollout to L=1 by setting `--rollout_min_length 1 --rollout_max_length 1` in runs.

- `mbpo_pytorch/predict_env.py` (b/mbpo_pytorch/predict_env.py#L1)
  - Add a branch for `model_type == 'cfm'` that calls `predict()` on the CFM model.
  - Return shapes must match baseline: ensemble means/vars of `[reward, Δs]` with shape `[E, B, 1+state_dim]` where `means[:, :, 1:]` are Δs and are added to `obs` downstream.
  - Keep elite sampling behavior (use `self.model.elite_model_idxes`) identical.

- `mbpo_pytorch/cfm_model.py` (new)
  - Class `CFMEnsembleModel` with the same public API as `EnsembleDynamicsModel`:
    - `train(inputs, labels, batch_size=256, holdout_ratio=0.2, ...)`
    - `predict(inputs, batch_size=1024, factored=True)` → returns `(ensemble_means, ensemble_vars)`.
  - Internals per ensemble member:
    - Reward head: MLP predicting reward (learned), same target as baseline labels.
    - Δs head: conditional rectified flow operating in Δs space.
  - Elite selection mirrors baseline: compute holdout MSE on labels; maintain `elite_model_idxes`.

---

## 4) CFM details (Δs head)

**Target** Learn `p(Δs | s, a)`; reward is learned via a separate MLP head.

**Path / reference**
- Condition: `c = concat(norm(s), norm(a))` if normalization is used for inputs (see Section 5).
- Reference: `x0 ~ N(0, I)` with `dim(x0) = dim(Δs)`.
- Path: `x_τ = (1 − τ) x0 + τ x1`, `τ ~ Uniform[0,1]`, `x1 = Δs` (optionally normalized for the Δs head only).

**Objective**
- Vector field: `u_θ(x_τ, τ, c)`; target velocity `v* = x1 − x0`.
- Loss: `E_{(s,a,Δs), x0, τ} ||u_θ − (x1 − x0)||^2`.
- Network: MLP 3×256 with SiLU; 32‑dim Fourier features for τ.
- Optimizer: AdamW (lr 3e‑4, wd 1e‑2), cosine decay, 5k warmup.
- Stabilization: grad clip 1.0; optional velocity penalty λ_vel = 1e‑4; optional EMA (0.995) at sampling only.

**Sampler**
- Euler integrate `dx/dτ = û_θ(x, τ, c)` from τ=0→1 with `N_int=2` steps.
- Output `Δŝ = x(1)`; next state `s_next = s + Δŝ` (matching baseline addition performed in `predict_env`).

**Ensemble**
- Size K = args.num_networks; elite size = args.num_elites.
- Diversity from bootstrap and init seeds (Stage 1); shared input scaling consistent with baseline.

---

## 5) Normalization policy (Stage 1 and ablations)

- Stage 1 (default): match baseline to avoid confounds.
  - Keep existing `StandardScaler` behavior in `EnsembleDynamicsModel`: fit on inputs only at each retrain within `train_predict_model`.
  - Use the same transform for CFM inputs `[s, a]` so `predict_env` behavior remains identical.
- Stage 1.5 (ablation): frozen normalizer and Δs‑specific scaling.
  - Introduce a shared normalizer covering keys `{s, a}` for inputs and optionally `{Δs, r}` for targets.
  - Freeze after a warmup window of real data; apply the same policy to both BNN and CFM.
  - Report impact on model error and return.

Rationale: keep single‑variable change in Stage 1; move normalization innovations into ablations.

---

## 6) Training and rollout mapping (to repo args)

- Fixed L=1: set `--rollout_min_length 1 --rollout_max_length 1`.
- Keep existing frequencies and ratios unless explicitly compared:
  - `--model_train_freq 250`, `--rollout_batch_size 100000`, `--num_train_repeat 20`, `--real_ratio 0.05`.
- Keep replay sizes and policy batch sizes unchanged for fairness.
- For seeds, run 5 seeds by `--seed {0..4}` and aggregate.

---

## 7) Metrics and logging

- Returns: average return vs. environment steps; AUC(0–300k).
- Model fidelity: 1‑step NRMSE on Δs and 5‑step rollout RMSE on held‑out real transitions.
- Cost: wall‑clock for model training epochs and rollout generation; samples/sec for rollout; time‑to‑target‑return (median across seeds).
- Optional uncertainty diagnostics: ensemble spread of reward and Δs at 1‑step.

Implementation notes:
- Reuse existing plotting where possible (`make_plot.py`); add timers around model `train()` and rollout to collect cost metrics.

### 7.1) Cost model and trade‑offs
- CFM Δs head uses integration with `N_int` steps; BNN uses a single forward pass. Expect slower per‑sample rollout for CFM.
- Report: (i) rollout throughput, (ii) training epoch wall‑clock, (iii) total time to reach fixed return thresholds, and (iv) AUC per minute.
- Decision rule: prioritize sample‑efficiency and time‑to‑return, not raw rollout throughput alone.

---

## 8) How to run

- Baseline MBPO (BNN, PyTorch):
  - `python mbpo_pytorch/main_mbpo.py --env_name Hopper-v2 --model_type pytorch --rollout_min_length 1 --rollout_max_length 1`

- Flow‑MBPO (CFM):
  - After adding `cfm_model.py` and a `cfm` branch in `main_mbpo.py` and `predict_env.py`:
  - `python mbpo_pytorch/main_mbpo.py --env_name Hopper-v2 --model_type cfm --rollout_min_length 1 --rollout_max_length 1`

Repeat for `Walker2d-v2`. Run seeds {0,1,2,3,4} and aggregate mean ± 95% CI.

Baseline‑validation sweep (BNN): run small grids over `--learning_rate {1e-3,3e-4}` and `--weight_decay {0,1e-5,1e-4}`; keep other args identical; select best by holdout model error and early AUC.

---

## 9) Evaluation protocol

- Primary: return mean ± 95% CI across seeds; AUC(0–300k).
- Secondary: 1‑step NRMSE(Δs), 5‑step RMSE on held‑out real data.
- Cost: wall‑clock for model train per period; rollout generation throughput; time‑to‑target‑return thresholds (e.g., 2k/3k/4k for Hopper‑v2; set per‑env based on baseline validation).
- Report identical SAC hyperparameters and rollout settings across both models.

Decision matrix (Stage‑1): declare CFM favorable if any Stage‑1 pass criterion is met and cost acceptance holds (Section 1).

---

## 10) Risks and mitigations

- CFM sampling cost: start with `N_int=2` and `L=1`; consider Stage‑1.5 distilled one‑step sampler if needed.
- Interface drift: enforce identical `train/predict` signatures and shapes between BNN and CFM.
- Normalization confounds: keep baseline input scaling in Stage 1; ablate frozen/shared normalizers later.
- Env support: stay with Hopper‑v2/Walker2d‑v2 until termination functions are added for others.

---

## 12) Stage‑2 plan — longer horizons (L>1)

Goal: test the core value proposition that CFM supports longer, more stable rollouts than BNN.

- Protocol: increase `L` progressively (e.g., 1→5→15) under identical SAC and retrain cadence; keep real‑model ratio fixed initially.
- Stability checks: compare return AUC, compounding error (k‑step RMSE), and model bias diagnostics vs. horizon for both models.
- Optional safety: introduce simple trust scheduling shared by both models (e.g., train‑step‑based horizon schedule) only after equal‑footing tests.
- Success: CFM achieves higher AUC at L>1 and/or reaches target return with fewer env steps or less wall‑clock than BNN at the same L.

---

## 11) Appendix — API contracts

- `CFMEnsembleModel.train(inputs, labels, batch_size=256, holdout_ratio=0.2, ...)`
  - `inputs = concat(s, a)`; `labels = concat(reward, Δs)` (match baseline shapes).
  - Returns nothing; updates `elite_model_idxes` like the baseline.

- `CFMEnsembleModel.predict(inputs, batch_size=1024, factored=True)`
  - Returns `(means, vars)` with shape `[E, B, 1+state_dim]`.
  - For CFM, `vars` can be the empirical variance across ensemble members and Monte‑Carlo samples; set MC samples to 1 by default for speed.
