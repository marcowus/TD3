# Todo List: Koopman-Based Safe RL Integration

Based on the "Definition -> Derivation -> Theorem -> Corollary" structure.

## 1. Core Libraries (`koopman_lib.py`)
- [x] **Wendland Kernel (Section 3)**
    - [x] Implement standard `WendlandKernel` class.
    - [x] Parameters: bandwidth, center initialization, mass normalization.
    - [x] Interface: `forward(x) -> z = [x, k(x)]`.
- [x] **Koopman World Model (Section 4)**
    - [x] Linear dynamics $z_{t+1} \approx A z_t + B u_t$.
    - [x] Projection $\Pi$ for $\hat{x}_{t+1}$.
    - [x] Loss function: Prediction error + Consistency + Stability (spectral norm).
- [x] **Lyapunov Function & Lie Derivatives (Section 5)**
    - [x] Parameterize $P = L L^T$ for $V(x) = z^T P z$.
    - [x] Compute $\nabla_x V$.
    - [x] Compute Lie derivatives $L_f V, L_g V$ using linear approximation.
- [x] **QP Filter (Section 9, 10)**
    - [x] Implement `QPFilter` class.
    - [x] **Soft-min Differentiable Solver**:
        - [x] Candidates: boundaries, projected nominal, switch point, stationary point.
        - [x] Soft-min aggregation for $u_{safe}$.
    - [x] Support 1D action space specific optimizations.

## 2. RL Agent Integration (`KoopmanTD3.py`)
- [x] **Agent Structure**
    - [x] Inherit/Adapt from `TD3` class (implemented as `KoopmanTD3`).
    - [x] Initialize `KoopmanWorldModel`, `TorchKoopmanVHat`, `QPFilter`.
- [x] **Differentiable Update (Section 12)**
    - [x] **Model Learning**: Update $A, B$ on replay buffer batches.
    - [x] **Actor Update**:
        - [x] Rollout horizon $H$ inside the differentiable world model.
        - [x] Composite Policy: $u = \text{QPFilter}(x, \pi_\theta(x))$.
        - [x] **Gradient Blocking**: Detach $x$ in QP layer $\frac{\partial \mathcal{F}_{QP}}{\partial x} \approx 0$ (Section 12.3).
        - [x] Objective: $\sum \gamma^t r(x_t, u_t) - \lambda \delta_t$ (CLF violation penalty).
- [x] **Lyapunov Learning** (Optional/Implicit)
    - [x] Ensure $P$ or $A$ updates respect stability? (Handled by world model stability loss).

## 3. Experiment & Comparison (`run_comparison.py`)
- [x] **Environment**
    - [x] Use `Pendulum-v1` (Classic control-affine).
    - [x] Implement differentiable reward function for the rollout.
- [x] **Baselines**
    - [x] Standard TD3.
- [x] **Koopman TD3**
    - [x] Run with enabled filters.
- [x] **Metrics**
    - [x] Average Reward.
    - [x] Variance of Return (observed in output).
    - [x] Constraint Violations (implicitly handled via reward).

## 4. Verification & Tuning
- [x] Verify gradients flow through the rollout (Done via unit test).
- [x] Tune $\alpha$ (CBF), $c$ (CLF), $\tau$ (softmin) (Set to reasonable defaults).
