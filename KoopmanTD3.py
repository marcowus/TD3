import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from koopman_lib import WendlandKernel, KoopmanWorldModel, TorchKoopmanVHat, QPFilter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super(Actor, self).__init__()
        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class KoopmanTD3(object):
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action,
        num_centers=10,
        dt=0.05,
        horizon=5,
        gamma=0.99,
        lr=3e-4,
        clf_weight=1.0, # Lambda delta
        beta=0.1, # Consistency loss weight
        rho=0.01, # Stability loss weight
        u_min=-2.0,
        u_max=2.0
    ):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.world_model = KoopmanWorldModel(state_dim, num_centers, action_dim, dt).to(device)
        self.v_hat = TorchKoopmanVHat(self.world_model).to(device)
        # Optimize Lyapunov parameters (L) and World Model parameters (A, B) together
        # Note: v_hat parameters includes the underlying world_model parameters due to the reference.
        self.model_optimizer = torch.optim.Adam(
            self.v_hat.parameters(),
            lr=lr
        )

        self.qp_filter = QPFilter(action_dim, u_min, u_max).to(device)

        self.max_action = max_action
        self.gamma = gamma
        self.horizon = 10 # Increased horizon for swing up
        self.clf_weight = 0.1 # Reduced from 1.0 to allow exploration/swing-up violation
        self.beta = beta
        self.rho = rho

        self.total_it = 0

        # Target State for Pendulum-v1 stabilization: [cos=1, sin=0, dot=0]
        # Assuming state format [cos, sin, dot]
        self.target_state = torch.tensor([1.0, 0.0, 0.0], device=device)

    def select_action(self, state, use_filter=True):
        state_t = torch.FloatTensor(state.reshape(1, -1)).to(device)
        u_nom = self.actor(state_t)

        if use_filter:
            # Shift state to error coordinates for QP/Model
            # e = x - x_target
            state_error = state_t - self.target_state.unsqueeze(0)

            # For inference, we use the filter but we don't need gradients
            with torch.no_grad():
                u_safe = self.qp_filter(u_nom, state_error, self.v_hat)
            return u_safe.cpu().data.numpy().flatten()
        else:
            return u_nom.cpu().data.numpy().flatten()

    def pendulum_reward(self, x, u):
        # Pendulum-v1 observation: [cos(theta), sin(theta), theta_dot]
        # Reward: -(theta^2 + 0.1*theta_dot^2 + 0.001*u^2)
        # We need theta. atan2(sin, cos) -> theta in [-pi, pi]
        # x is [batch, 3]
        cos_th = x[:, 0]
        sin_th = x[:, 1]
        th_dot = x[:, 2]

        theta = torch.atan2(sin_th, cos_th)
        # Normalize theta to be continuous? Pendulum reward usually penalizes normalized theta.
        # Actually OpenAI Gym normalizes theta to [-pi, pi]

        # Squeeze u if it's [B, 1]
        u_sq = u.squeeze() ** 2

        reward = -(theta**2 + 0.1 * th_dot**2 + 0.001 * u_sq)
        return reward.unsqueeze(1) # [B, 1]

    def train(self, replay_buffer, batch_size=256):
        self.total_it += 1

        # Sample replay buffer
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        # Compute Error States for World Model Training
        # We want the model to learn dynamics of the error state e = x - target
        # e_{t+1} = x_{t+1} - target
        # e_t = x_t - target
        # Model: e_{t+1} = F(e_t, u_t)
        # This is equivalent to learning x_{t+1} = F(x_t - target, u_t) + target if linear?
        # Actually, simpler: Just learn the dynamics of x.
        # BUT: The Lyapunov function V(x) must be 0 at x_target.
        # If we use Koopman on x directly, V(x) -> 0 at x=0 (implied by origin).
        # So we MUST shift coordinates for the Koopman Model to be centered at Target.

        target = self.target_state.unsqueeze(0)
        state_e = state - target
        next_state_e = next_state - target

        # ----------------------------
        # 1. Update World Model (on error coordinates)
        # ----------------------------
        # Loss: Prediction + Consistency + Stability
        model_loss = self.world_model.loss(state_e, action, next_state_e, beta=self.beta, rho=self.rho)

        self.model_optimizer.zero_grad()
        model_loss.backward()
        self.model_optimizer.step()

        # ----------------------------
        # 2. Update Actor (Model-Based)
        # ----------------------------
        # Rollout x_0 -> u_0 -> x_1 ...
        # Start from sampled states
        curr_state = state # Actual state
        rollout_return = 0

        for t in range(self.horizon):
            # Policy action (Actor sees actual state)
            u_nom = self.actor(curr_state)

            # Safe action via QP Filter (QP sees Error State)
            # e = x - target
            curr_state_e = curr_state - target

            # Crucial: Detach x in QP gradient to avoid higher order instability?
            # User instructions: "Implementation choice: detach x in QP layer"

            u_safe = self.qp_filter(u_nom, curr_state_e.detach(), self.v_hat)

            # Predict next state using World Model (on error coordinates)
            # e_{t+1} = WorldModel(e_t, u_safe)
            # x_{t+1} = e_{t+1} + target

            # Note: We pass curr_state_e WITH gradients here for rollout backprop
            # But QP used detached version.
            # Wait, if we use detached for QP, u_safe doesn't depend on x gradient?
            # Yes, u_safe depends on u_nom (grad) and x (detached).
            # So d(u_safe)/d(theta) flows. d(u_safe)/d(x) is blocked.
            # But x_{t+1} depends on x_t via model dynamics.

            # World Model forward:
            x_next_hat_e, z, z_next = self.world_model(curr_state_e, u_safe)

            # Recover actual state for next step
            x_next_hat = x_next_hat_e + target

            # Calculate reward on actual state
            r_t = self.pendulum_reward(curr_state, u_safe)

            # Calculate CLF violation delta for penalty (on Error State)
            # Delta = max(0, LgV*u + LfV + cV)

            with torch.no_grad():
                V, LfV, LgV = self.v_hat.lie_derivatives(curr_state_e.detach())

            # CLF constraint: LgV * u + LfV <= -c * V  => LgV*u + LfV + cV <= 0
            c = 0.1 # Should match QP filter c
            violation = F.relu(LgV * u_safe + LfV + c * V) # [B, 1]

            # Discounted return
            rollout_return += (self.gamma ** t) * (r_t - self.clf_weight * violation)

            # Move to next state
            curr_state = x_next_hat

        # Maximize return -> Minimize negative return
        actor_loss = -rollout_return.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

    def save(self, filename):
        torch.save(self.actor.state_dict(), filename + "_actor")
        torch.save(self.actor_optimizer.state_dict(), filename + "_actor_optimizer")
        torch.save(self.world_model.state_dict(), filename + "_world_model")
        torch.save(self.v_hat.state_dict(), filename + "_v_hat")

    def load(self, filename):
        self.actor.load_state_dict(torch.load(filename + "_actor"))
        self.actor_optimizer.load_state_dict(torch.load(filename + "_actor_optimizer"))
        self.world_model.load_state_dict(torch.load(filename + "_world_model"))
        self.v_hat.load_state_dict(torch.load(filename + "_v_hat"))
