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
        # Optimize world model parameters. L in v_hat is fixed to Identity (or could be trained if loss added)
        self.model_optimizer = torch.optim.Adam(
            self.world_model.parameters(),
            lr=lr
        )

        self.qp_filter = QPFilter(action_dim, u_min, u_max).to(device)

        self.max_action = max_action
        self.gamma = gamma
        self.horizon = horizon
        self.clf_weight = clf_weight
        self.beta = beta
        self.rho = rho

        self.total_it = 0

    def select_action(self, state, use_filter=True):
        state_t = torch.FloatTensor(state.reshape(1, -1)).to(device)
        u_nom = self.actor(state_t)

        if use_filter:
            # For inference, we use the filter but we don't need gradients
            with torch.no_grad():
                u_safe = self.qp_filter(u_nom, state_t, self.v_hat)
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

        # ----------------------------
        # 1. Update World Model
        # ----------------------------
        # Loss: Prediction + Consistency + Stability
        model_loss = self.world_model.loss(state, action, next_state, beta=self.beta, rho=self.rho)

        self.model_optimizer.zero_grad()
        model_loss.backward()
        self.model_optimizer.step()

        # ----------------------------
        # 2. Update Actor (Model-Based)
        # ----------------------------
        # Rollout x_0 -> u_0 -> x_1 ...
        # Start from sampled states
        curr_state = state
        rollout_return = 0

        for t in range(self.horizon):
            # Policy action
            u_nom = self.actor(curr_state)

            # Safe action via QP Filter
            # Crucial: Detach x in QP gradient to avoid higher order instability?
            # User instructions: "Implementation choice: detach x in QP layer"
            # u_safe = QP(x.detach(), u_nom)

            # Note: QPFilter in lib takes (u_nom, x, v_hat).
            # We should pass x.detach() as the 'x' argument, but keep u_nom with grads.
            # v_hat depends on x, so lie derivatives depend on x.
            # If we detach x, we compute LfV(x_det), LgV(x_det) which are constant w.r.t current graph.
            # Then u_safe depends on u_nom (grad) and these constants.

            u_safe = self.qp_filter(u_nom, curr_state.detach(), self.v_hat)

            # Predict next state using World Model
            # x_{t+1} = WorldModel(x_t, u_safe)
            # Here we need gradients through x_t to flow from x_{t+1} back to x_t (for previous actions),
            # AND through u_safe to u_nom to actor parameters.

            x_next_hat, z, z_next = self.world_model(curr_state, u_safe)

            # Calculate reward
            # Assuming Pendulum env for now. Ideally this is configurable.
            r_t = self.pendulum_reward(curr_state, u_safe)

            # Calculate CLF violation delta for penalty
            # Delta = max(0, LgV*u + LfV + cV)
            # We re-compute derivatives to get the value for loss (optional: detach or not?)
            # The penalty encourages policy to output feasible actions.
            # Use current state with grads?
            # "The penalty encourages policy to output feasible actions" -> yes, we need grad of delta w.r.t u_safe (and u_nom).
            # We already computed LfV, LgV inside QP filter with detached x.
            # Let's re-use them or re-compute. Since QP returns u_safe, we can check violation.
            # Using detached x for derivatives is consistent with the QP construction.

            with torch.no_grad():
                V, LfV, LgV = self.v_hat.lie_derivatives(curr_state.detach())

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
