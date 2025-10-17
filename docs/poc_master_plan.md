# Flow-MBPO PoC - Stage 1 (Confounder free)

## 0) TL;DR

Replace the Gaussian ensemble in MBPO with a Conditional Flow Matching (CFM) world model that learns in the normalized residual space of Δs. Use a fixed rollout horizon L=1, no trust gates, no retries, no horizon schedules. Normalize s, a, Δs, r with a shared normalizer that is frozen after warmup using only real data. Evaluate with identical SAC settings and mixing schedules. Report returns, prediction error, distribution quality, calibration, and wall clock. Only after passing Stage 1, consider trust controllers in Stage 2.

---

## 1) Scope and success criteria

**Environments**

* HalfCheetah-v4 (obs 17, act 6)
* Walker2d-v4 (obs 17, act 6)
* Ant-v4 (obs 111, act 8)

**Primary question**
Does a CFM residual model of Δs produce better control performance and rollout fidelity than a Gaussian residual model under identical MBPO training with L=1 and no gating.

**Stage-1 pass criteria** (any one)

1. At equal environment steps, Flow-MBPO (L=1) average return is at least 5 percent higher than Gaussian MBPO.
2. Learning curve AUC in the first 300k steps is higher.
3. One-step NRMSE and five-step rollout RMSE of the world model are lower without worse return.

Seeds 0,1,2,3,4. Report mean and 95 percent CI. Evaluate every 10k env steps with 10 episodes.

---

## 2) System design

### 2.1 Directory layout

```
flow_mbpo_poc/
  configs/
    halfcheetah_stage1.yaml
    walker2d_stage1.yaml
    ant_stage1.yaml
    halfcheetah_stage1p5.yaml      # optional distilled sampler
  sac/
    sac.py
    replay_memory.py
  models/
    worldmodel_base.py
    cfm_dynamics.py                # flow head for Δs
    gaussian_dynamics.py           # Gaussian head for Δs
    reward_head.py                 # MLP reward, optional
    normalizer.py
  rollout/
    rollout_manager.py             # Stage 1: simple branching, no gating
  env/
    predict_env.py                 # model rollout wrapper
  utils/
    metrics.py
    logging.py
  tests/
    test_normalizer.py
    test_cfm_path.py
    test_rollout_error.py
  main.py
  evaluate.py
  scripts/
    run_baselines.sh
    run_ablate_stage1.sh
```

### 2.2 Clean interfaces

```python
# models/worldmodel_base.py
from typing import Dict, Tuple, Protocol
import torch

class WorldModel(Protocol):
    def fit(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]: ...
    def predict_next(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]: ...
    def set_stats(self, stats): ...
    def get_interval(self, s, a, q=(0.05, 0.95)) -> Tuple[torch.Tensor, torch.Tensor]: ...
```

* `predict_next` returns one next state and reward sample using one ensemble member chosen uniformly at random.
* `get_interval` is for calibration plots only in Stage 1.
* All normalization happens inside the world model. SAC always sees raw tensors.

### 2.3 Normalization policy

* Keys: `"s", "a", "Δs", "r"`. Each has running mean, var, count.
* Compute `Δs = s_next − s` on raw scale, then normalize with dedicated Δs stats.
* Update stats using **only real env data** during warmup, then **freeze**.
* Shared normalizer across the ensemble to avoid scale drift.
* Pre-norm clipping by per-dimension 0.1 and 99.9 percentiles computed on warmup data.

### 2.4 Predictors

* **Δs head**

  * CFM vector field in normalized residual space `Δs_norm`.
  * Inputs: `x_τ`, `τ` embedding, `s_norm`, `a_norm`.
  * Output: velocity estimate with the same dimension as `Δs`.
* **Reward head**

  * Two options, pick one and keep it for both baselines:

    * Mode `exact`: compute env reward for synthetic transitions.
    * Mode `learned`: MLP on `[s_norm, a_norm]` predicting `r_norm`.
  * Stage 1 headline uses one consistent mode for both Gaussian and CFM.

---

## 3) CFM details for Δs (rectified flow, conditional)

**Target distribution**
Learn `p(Δs_norm | s_norm, a_norm)`.

**Reference distribution and path**

* Condition: `c = concat(s_norm, a_norm)`.
* Target: `x1 = Δs_norm`.
* Reference: `x0 ~ N(0, I)` with the same dimension as `Δs`.
* Linear path: `x_τ = (1 − τ) x0 + τ x1`, with `τ ~ Uniform[0, 1]`.

**Training objective**

* Target velocity: `v*(x_τ, τ, c) = x1 − x0`.
* Model: `u_θ(x_τ, τ, c)` (MLP 3x256, SiLU, Fourier time features dim 32).
* Loss:

  ```
  L = E_{(s,a,Δs), x0, τ} || u_θ(x_τ, τ, c) − (x1 − x0) ||^2
  ```
* Optimizer: AdamW, lr 3e-4, wd 0.01, cosine decay, 5k warmup.
* Stabilization: gradient clipping 1.0, EMA 0.995 used only at sampling time, optional velocity magnitude penalty λ_vel = 1e-4.

**Sampler**

* Start from `x0 ~ N(0, I)`.
* Integrate `dx/dτ = û_θ(x, τ, c)` from τ=0 to 1 with Euler, `N_int = 2` for Stage 1.
* Output `Δs_pred_norm = x(τ=1)`. Denormalize to `Δs_pred`, then `s_next = s + Δs_pred`.

**Ensemble**

* K = 5 independent members with bootstrap fraction 0.8 per fit call.
* Shared normalizer across members.
* In Stage 1, diversity is from bootstrap and init seeds only.

---

## 4) Reward head

If mode `learned`:

* Architecture: MLP 256-256 SiLU, input `[s_norm, a_norm]`, output `r_norm`.
* Loss: L2 on normalized reward.
* Optimizer: AdamW(lr 3e-4, wd 0.01), cosine decay, 5k warmup.
* Optional: `stopgrad_delta` if including `Δs_pred_norm` as context, but Stage 1 uses no Δs context for fairness.

If mode `exact`:

* Use environment reward function for synthetic transitions in both baselines.

---

## 5) Integration into MBPO (Stage 1)

### 5.1 Fixed branching rollout

* Every `rollout_period` env steps, sample `num_branches` states from `D_env` and branch with **horizon L = 1**.
* For each state, draw action from current policy, choose an ensemble member uniformly, predict one next state and reward, and push the transition to `D_model`.
* No trust gates, no retries, no horizon schedules.

### 5.2 Mixing and warmup

* Warmup `warmup_steps = 20k` real env steps. Update and freeze normalizer at the end of warmup.
* Linear mix to target `mix_ratio = 0.8` by step 200k.
* Hard constraint in each SAC minibatch: at least 20 percent transitions from `D_env`.

### 5.3 Update frequencies

* After each real step: `policy_updates_per_env_step = 20` SAC updates on mixed batches.
* World model: every `model_update_period = 250` env steps, do `model_updates_per_period = 500` gradient steps.
* Rollout: every `rollout_period = 1000` env steps, generate `num_branches = 20000` transitions with L=1.

---

## 6) Parameters for Stage 1

### 6.1 Global

* device: cuda
* seeds: [0, 1, 2, 3, 4]
* eval_episodes: 10 at every 10k env steps
* total_env_steps: 1.0e6 for HalfCheetah

### 6.2 SAC

* actor, critic: MLP 256-256 SiLU
* policy: Tanh Gaussian
* gamma: 0.99
* tau_target: 0.005
* actor_lr: 3e-4
* critic_lr: 3e-4
* alpha: auto, init 0.2
* batch_size_sac: 256
* replay_capacity: 1e6
* policy_updates_per_env_step: 20

### 6.3 World model - CFM Δs

* ensemble_size K: 5
* hidden_dim: 256, layers: 3, activation: SiLU
* fourier_tau_dim: 32
* optimizer: AdamW(lr 3e-4, wd 0.01), cosine decay, warmup 5k
* grad_clip_norm: 1.0
* ema_decay: 0.995
* lambda_vel: 1e-4
* batch_size_model: 1024
* N_int: 2 (Euler)
* bootstrap_fraction: 0.8

### 6.4 World model - Gaussian Δs baseline

* Same ensemble size and MLP backbone.
* Predict mean and diagonal variance of `Δs_norm`, sample during rollout.
* Train with NLL in normalized space.
* Same optimizer, warmup, clipping, EMA off.

### 6.5 Reward head

* Mode: choose one for both baselines

  * `exact` or `learned` as defined above.

### 6.6 Rollout

* rollout_period: 1000 env steps
* num_branches: 20000
* horizon L: 1

### 6.7 Mixing and warmup

* warmup_steps: 20000
* mix_ratio_target: 0.8 by step 200k
* min_env_fraction_per_batch: 0.2

---

## 7) MBPO vs Flow-MBPO mapping (Stage 1)

| Aspect                  | MBPO Gaussian ensemble                                         | Flow-MBPO CFM (Stage 1)                               |
| ----------------------- | -------------------------------------------------------------- | ----------------------------------------------------- |
| Dynamics representation | Ensemble predicting mean and diag variance of `Δs_norm`        | Ensemble of conditional rectified flows for `Δs_norm` |
| Sampling cost           | O(1) per step                                                  | O(N_int) substeps, here N_int = 2                     |
| Multimodality           | Limited, mean-variance Gaussian                                | Captured via x0 noise and flow                        |
| Trust mechanism         | None in Stage 1                                                | None, fixed L = 1                                     |
| Reward path             | Exact or learned, keep consistent                              | Exact or learned, same choice                         |
| Normalizer              | Shared across members, frozen after warmup                     | Shared across members, frozen after warmup            |
| Data mixing             | Warmup then linear schedule with min 20 percent real per batch | Same schedule and constraint                          |

---

## 8) Implementation notes and code skeletons

### 8.1 RunningNormalizer

```python
# models/normalizer.py
import torch

class RunningNormalizer:
    def __init__(self, eps=1e-6):
        self.eps = eps
        self.count = {k: 0 for k in ["s","a","Δs","r"]}
        self.mean  = {k: None for k in ["s","a","Δs","r"]}
        self.M2    = {k: None for k in ["s","a","Δs","r"]}
        self.frozen = False
        self.clip_percentile = (0.1, 99.9)

    def update(self, tensors: dict):
        if self.frozen: return
        for k, x in tensors.items():
            if x is None: continue
            x = x.detach()
            b, d = x.shape[0], x.shape[-1]
            if self.mean[k] is None:
                self.mean[k] = x.mean(dim=0)
                self.M2[k]   = ((x - self.mean[k])**2).sum(dim=0)
                self.count[k] = b
            else:
                delta = x.mean(dim=0) - self.mean[k]
                total = self.count[k] + b
                new_mean = self.mean[k] + delta * b / total
                self.M2[k] += ((x - new_mean)**2).sum(dim=0) + self.count[k]*b/total * (delta**2)
                self.mean[k] = new_mean
                self.count[k] = total

    def std(self, k):
        n = max(self.count[k] - 1, 1)
        var = self.M2[k] / n
        return torch.sqrt(var + self.eps)

    def norm(self, x, k):
        return (x - self.mean[k]) / self.std(k)

    def denorm(self, x, k):
        return x * self.std(k) + self.mean[k]

    def freeze(self):
        self.frozen = True
```

### 8.2 CFM sampler for Δs_norm

```python
# models/cfm_dynamics.py
import torch

def euler_sample_delta(v_theta, s_norm, a_norm, N_int=2):
    B = s_norm.size(0)
    D = v_theta.out_dim
    x = torch.randn(B, D, device=s_norm.device)   # x0 ~ N(0, I)
    tau = torch.zeros(B, 1, device=s_norm.device)
    dt = 1.0 / N_int
    for _ in range(N_int):
        v = v_theta(x, tau, s_norm, a_norm)       # predicts x1 - x0 at (x, tau, cond)
        x = x + dt * v
        tau = tau + dt
    return x  # approximates Δs_norm
```

### 8.3 Simple branching rollout

```python
# rollout/rollout_manager.py
def simple_branch(world, s_batch, policy, horizon=1):
    s = s_batch
    out = []
    for _ in range(horizon):
        a = policy.act(s)
        s_next, r = world.predict_next(s, a)      # single sample, random ensemble member
        out.append((s, a, r, s_next))
        s = s_next
    return out
```

### 8.4 Tests to avoid silent bugs

* `test_normalizer.py`: identity of `denorm(norm(x))` per key, tolerance 1e-5.
* `test_cfm_path.py`: with synthetic linear Gaussian data, CFM learns the correct residual mapping and beats a constant predictor.
* `test_rollout_error.py`: five-step error decreases over training on a frozen dataset.

---

## 9) Metrics and logging

Log to TensorBoard or W&B:

* Returns: `env/episode_return_mean`, `env/episode_return_ci`, AUC_0_300k.
* Model losses: `model/cfm_loss`, `model/gauss_nll`, `model/reward_loss`, `model/grad_norm`.
* Fidelity: `quality/one_step_nrmse`, `quality/five_step_rmse`.
* Distribution quality: `quality/energy_score`, `quality/crps_proxy`.
* Calibration: empirical coverage at 50 percent and 90 percent for ensemble predictive intervals.
* Data mix: `data/denv_fraction`, `data/dmodel_fraction`, `data/branches_per_period`.
* Throughput and compute: `throughput/samples_per_sec`, `compute/wallclock_to_threshold_R1_R2_R3`.

Remove any gate metrics from Stage 1.

---

## 10) YAML config example (`configs/halfcheetah_stage1.yaml`)

```yaml
env:
  name: HalfCheetah-v4
  max_steps: 1000000
  eval_interval: 10000
  eval_episodes: 10
  seeds: [0,1,2,3,4]

sac:
  hidden: 256
  gamma: 0.99
  tau_target: 0.005
  actor_lr: 3e-4
  critic_lr: 3e-4
  alpha_init: 0.2
  batch_size: 256
  updates_per_env_step: 20
  replay_capacity: 1000000

world:
  family: CFM                   # or GAUSSIAN
  ensemble_size: 5
  normalizer:
    freeze_after_warmup: true
    clip_percentile: [0.1, 99.9]
  cfm:
    hidden: 256
    layers: 3
    fourier_tau_dim: 32
    lr: 3e-4
    weight_decay: 0.01
    cosine_decay: true
    warmup_steps: 5000
    grad_clip: 1.0
    ema_decay: 0.995
    lambda_vel: 1.0e-4
    batch_size: 1024
    N_int: 2
    bootstrap_fraction: 0.8
  gaussian:
    hidden: 256
    layers: 3
    lr: 3e-4
    weight_decay: 0.01
    cosine_decay: true
    warmup_steps: 5000
    grad_clip: 1.0
    batch_size: 1024
    bootstrap_fraction: 0.8
  reward:
    mode: learned               # or exact
    hidden: 256
    layers: 2
    lr: 3e-4
    weight_decay: 0.01
    warmup_steps: 5000

rollout:
  period_env_steps: 1000
  num_branches: 20000
  horizon: 1

mixing:
  warmup_env_steps: 20000
  mix_ratio_target: 0.80
  mix_ratio_target_step: 200000
  min_env_fraction_per_batch: 0.20

logging:
  backend: tensorboard
  metrics: [return, nrmse1, rmse5, energy_score, calibration, throughput, wallclock]
```

Optional Stage-1.5 config (`halfcheetah_stage1p5.yaml`) switches CFM sampler to a 1-step distilled predictor of `Δs_norm` with `N_int=1`.

---

## 11) How to run

**Baseline MBPO Gaussian**

```bash
python main.py \
  --config configs/halfcheetah_stage1.yaml \
  --world.family GAUSSIAN \
  --exp mbpo_gauss_L1 \
  --total_steps 1000000
```

**Flow-MBPO CFM**

```bash
python main.py \
  --config configs/halfcheetah_stage1.yaml \
  --world.family CFM \
  --exp flowmbpo_cfm_L1 \
  --total_steps 1000000
```

**Ablations (minimal and focused)**

```bash
bash scripts/run_ablate_stage1.sh
# Grid:
#   world.family in {GAUSSIAN, CFM}
#   target in {delta, s_next}            # headline uses delta
#   reward.mode in {exact, learned}      # pick one for headline
#   cfm.N_int in {2} and distilled {1}   # distilled is Stage 1.5
#   horizon in {0, 1}                    # L=0 shows benefit over just SAC
# 3 seeds for ablations
```

---

## 12) Evaluation protocol

* Report return mean and 95 percent CI across 5 seeds. Include AUC in first 300k steps.
* Report one-step NRMSE of Δs, five-step rollout RMSE on a held-out real buffer.
* Report energy score or CRPS proxy for distribution quality.
* Report calibration coverage for 50 percent and 90 percent ensemble intervals.
* Show realized real vs model fractions in SAC minibatches.
* Report throughput and wall clock to reach fixed return thresholds.
* For Ant-v4, keep N_int = 2 for cost control or switch to Stage-1.5 distilled sampler.

---

## 13) Known risks and mitigations

* Early model bias poisoning: warmup on real data, freeze normalizer after warmup, use gradual mix.
* Slow rollout sampling: N_int = 2 for Stage 1, optional Stage-1.5 distillation to 1-step sampler.
* Insufficient ensemble diversity: bootstrap 0.8 and different seeds, shared normalizer in Stage 1 to avoid scale drift.
* Reward instability: use one consistent reward path across both baselines, do not feed Δs context in Stage 1.
* CFM instability on Ant: clip pre-norm outliers by percentile and enable velocity penalty λ_vel.

---

## 14) Paper-style comparison items

* Return curves with CI and AUC on three MuJoCo tasks under identical SAC settings and data budgets.
* One-step and five-step errors that explain return differences.
* Distribution quality and calibration plots that demonstrate uncertainty behavior.
* Wall clock at equal env steps, and samples per second, to quantify the cost of N_int and the effectiveness of L=1.