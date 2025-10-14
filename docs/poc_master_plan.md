# Flow-MBPO: Proof-of-Concept Master Plan

This document outlines the implementation plan for a Proof-of-Concept (PoC) of Flow-MBPO, an algorithm designed to enhance Model-Based Policy Optimization (MBPO) by leveraging a high-fidelity world model built with Conditional Flow Matching (CFM).

## 1. Core Objective & Success Criteria

The primary goal is to replace the standard Gaussian ensemble dynamics model in MBPO with a CFM-based model to more accurately capture complex environmental dynamics.

- **Environment**: Start with `HalfCheetah-v4`, then extend to `Walker2d-v4` and `Ant-v4`.
- **Success Criteria**:
    1. Achieve a >5% higher average return compared to the original Gaussian-based MBPO given the same number of environment steps.
    2. Demonstrate a visibly steeper learning curve (improved sample efficiency) in the first 300k environment steps.
    3. Show stable performance improvement even with a short rollout horizon (L=1).

## 2. PoC Method Design

### 2.1. World Model: Conditional Flow Matching (CFM) Dynamics

- **Objective**: Learn the conditional distribution `p(x1 | s, a)`, where `x1 = concat(Δs, r)` and `Δs = s' - s`.
- **Vector Field Network (`v_theta`)**:
    - **Input**: `(x_tau, tau, s, a)`, where `x_tau` is the interpolated sample, `tau` is the time step, and `(s, a)` is the condition.
    - **Output**: The predicted vector field direction `u_hat`.
- **Loss Function (CFM)**:
    ```
    L = E_{tau~U(0,1), (s,a,s',r)~D} [ ||v_theta(x_tau, tau, s, a) - (x_1 - x_0)||_2^2 ]
    ```
    where `x_tau = (1 - tau) * x_0 + tau * x_1` and `x_0 ~ N(0, I)`.

- **Implementation Details**:
    - **Standardization**: `Δs`, `r`, and `a` will be normalized using a running z-score to stabilize training.
    - **Time Encoding**: `tau` will be encoded using Fourier features.
    - **Network Architecture**: A 3-layer MLP with 256 hidden units and SiLU activation.
    - **Ensemble**: An ensemble of K=5 independent CFM models will be used to capture epistemic uncertainty.
    - **ODE Solver**: A Heun 2nd-order solver with `N_int=4` integration steps will be used for generating samples.

### 2.2. Integration into the MBPO Loop

The standard MBPO cycle is adapted as follows:

1.  **Interact**: Collect real-world transitions `(s, a, r, s')` and store them in a replay buffer `D_env`.
2.  **Train Model**: Periodically train the K CFM dynamics models on batches from `D_env`.
3.  **Generate Virtual Data**:
    a. Sample starting states `s` from `D_env`.
    b. For a rollout horizon of `L` steps:
        i. Get action `a = pi(s)` from the current SAC policy.
        ii. Randomly select one of the K CFM models.
        iii. Solve the ODE `dx/dτ = v_theta(x_τ, τ, s, a)` from `τ=0` to `τ=1` to generate `x_1 = (Δs, r)`.
        iv. De-normalize to get `s' = s + Δs`.
        v. Store the virtual transition `(s, a, r, s')` in a separate replay buffer `D_model`.
        vi. Update the state: `s <- s'`.
4.  **Update Policy**: Train the SAC agent on mini-batches of mixed data from `D_env` and `D_model`.
5.  **Repeat**.

### 2.3. Trust Mechanism (Minimum Viable)

- **Ensemble Disagreement**: For a given `(s, a)`, generate a sample from each of the K models. If the variance of the resulting `s'` predictions exceeds a threshold (e.g., the 90th percentile of observed variances), discard the transition as untrustworthy.
- **Rollout Length Scheduling**: Start with a conservative horizon `L=1`. The horizon `L` can be dynamically adjusted based on a validation metric (e.g., MMD or Energy Distance between the generated and real `Δs` distributions on a held-out set).

## 3. Key Hyperparameters (for HalfCheetah-v4)

- **CFM Dynamics Model**:
    - Ensemble size `K`: 5
    - MLP: 3 hidden layers of 256 units, SiLU activation
    - Fourier dim for `tau`: 32
    - Batch Size: 1024
    - Optimizer: AdamW (lr=3e-4, weight_decay=0.01) with cosine decay
    - ODE integration steps `N_int`: 4
- **MBPO Settings**:
    - SAC: Tanh-Gaussian policy, 2 hidden layers of 256 units for actor and critic.
    - Gamma `γ`: 0.99
    - Target smoothing `τ_target`: 0.005
    - Replay buffer size: 1e6
    - Model rollout trigger: Every 1000 real steps, generate 20k transitions with `L=1`.
    - Disagreement threshold `q`: 0.9

## 4. Project Structure

The PoC will be implemented within the `flow_mbpo_poc/` directory, leveraging the existing SAC implementation and adding the new CFM-based components.

- `flow_mbpo_poc/main.py`: Main training loop.
- `flow_mbpo_poc/sac/sac.py`: The SAC agent.
- `flow_mbpo_poc/sac/replay_memory.py`: Replay buffers.
- `flow_mbpo_poc/models/cfm_dynamics.py`: **(New)** The core CFM world model.
- `flow_mbpo_poc/env/predict_env.py`: **(New)** Wrapper for generating model-based rollouts.
- `flow_mbpo_poc/utils.py`: **(New)** Helper functions (normalization, time encoding).