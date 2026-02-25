import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class WendlandKernel(nn.Module):
    def __init__(self, state_dim, num_centers, bandwidth=1.0, gamma=0.5, centers=None):
        super(WendlandKernel, self).__init__()
        self.state_dim = state_dim
        self.num_centers = num_centers
        self.bandwidth = bandwidth
        self.gamma = gamma

        # Kernel centers: can be initialized from data or randomly
        if centers is not None:
            self.centers = nn.Parameter(torch.FloatTensor(centers), requires_grad=False)
        else:
            self.centers = nn.Parameter(torch.randn(num_centers, state_dim), requires_grad=False)

        # Parameters for Wendland function (using C2 smoothness for d=2,4... roughly)
        # w(r) = (1-r)^4 * (1 + 4r) for r < 1
        # This is generic; prompt mentions l_p and polynomial p(r)

    def wendland_function(self, r):
        # Compact support: (1-r)^4 * (1+4r) is a common C2 Wendland kernel
        # Only valid for r in [0, 1]
        r = torch.clamp(r, 0.0, 1.0)
        return torch.pow(1 - r, 4) * (1 + 4 * r)

    def forward(self, x):
        # x: [batch_size, state_dim]
        # Calculate pairwise distances: |x - c|
        # Expand x to [batch, num_centers, state_dim]
        # Expand centers to [batch, num_centers, state_dim]

        if x.dim() == 1:
            x = x.unsqueeze(0)

        batch_size = x.size(0)

        # Standardize x if needed (skipped for now, assuming x is normalized or raw)
        # To do efficient distance:
        # dist_sq = x^2 + c^2 - 2xc
        # But brute force (x-c) is safer for stability and small dims

        x_exp = x.unsqueeze(1) # [B, 1, D]
        c_exp = self.centers.unsqueeze(0) # [1, N, D]

        dists = torch.norm(x_exp - c_exp, dim=2) # [B, N]
        r = dists / self.bandwidth

        # Weights
        w = self.wendland_function(r)
        w = torch.where(r >= 1.0, torch.zeros_like(w), w)

        # Mass normalization
        s = torch.sum(w, dim=1, keepdim=True) + 1e-6
        norm_factor = torch.pow(s, -self.gamma)

        k_features = w * norm_factor # [B, N]

        # Lifted state z = [x, k(x)]
        z = torch.cat([x, k_features], dim=1) # [B, D + N]

        return z

class KoopmanWorldModel(nn.Module):
    def __init__(self, state_dim, num_centers, action_dim, dt=0.05):
        super(KoopmanWorldModel, self).__init__()
        self.state_dim = state_dim
        self.lifted_dim = state_dim + num_centers
        self.action_dim = action_dim
        self.dt = dt

        self.lifting = WendlandKernel(state_dim, num_centers)

        # Linear Dynamics in Lifted Space: z+ = Az + Bu
        # A is [lifted_dim, lifted_dim], B is [lifted_dim, action_dim]
        # Initialize A near Identity, B small
        self.A = nn.Parameter(torch.eye(self.lifted_dim) + torch.randn(self.lifted_dim, self.lifted_dim)*0.01)
        self.B = nn.Parameter(torch.randn(self.lifted_dim, action_dim)*0.01)

    def forward(self, x, u):
        # x: [B, state_dim] or z: [B, lifted_dim]?
        # Interface says: x_t -> z_t -> z_{t+1} -> x_{t+1}
        z = self.lifting(x)
        z_next = F.linear(z, self.A) + F.linear(u, self.B)

        # Projection back to x: simply first state_dim components
        x_next_hat = z_next[:, :self.state_dim]

        return x_next_hat, z, z_next

    def loss(self, x, u, x_real_next, beta=0.1, rho=0.01):
        x_pred, z, z_pred = self.forward(x, u)

        # 1. Prediction error in x
        pred_loss = F.mse_loss(x_pred, x_real_next)

        # 2. Lifted consistency: z_real_next vs z_pred
        # Note: z_real_next comes from lifting x_real_next
        with torch.no_grad():
             z_real_next = self.lifting(x_real_next)

        consistency_loss = F.mse_loss(z_pred, z_real_next)

        # 3. Stability regularization: max(0, ||A|| - 1)^2
        # Use spectral norm (approximate with power iteration or just frobenius/l2 bound)
        # Torch doesn't have easy differentiable spectral norm for generic matrix optimization always
        # We can use Frobenius as proxy or just torch.linalg.norm(A, ord=2) if available
        # Implementation note: Prompt mentions "rho * max(0, |A|_2 - 1)^2"
        # |A|_2 is spectral norm.
        try:
            spectral_norm = torch.linalg.norm(self.A, ord=2)
        except:
            # Fallback if linalg.norm ord=2 not implemented for autograd in older torch
            # Use Frobenius which is an upper bound on spectral
             spectral_norm = torch.norm(self.A, p='fro')

        stability_loss = torch.pow(torch.relu(spectral_norm - 1.0), 2)

        total_loss = pred_loss + beta * consistency_loss + rho * stability_loss
        return total_loss

class TorchKoopmanVHat(nn.Module):
    def __init__(self, koopman_model):
        super(TorchKoopmanVHat, self).__init__()
        self.koopman = koopman_model
        self.lifted_dim = koopman_model.lifted_dim

        # Parametrize P = L L^T
        # Initialize L close to Identity
        self.L = nn.Parameter(torch.eye(self.lifted_dim))

    def get_P(self):
        return torch.mm(self.L, self.L.t())

    def forward(self, x):
        # V(x) = z^T P z
        z = self.koopman.lifting(x) # [B, lifted_dim]
        P = self.get_P()

        # Batched bilinear form: (zP * z).sum(-1)
        zP = torch.mm(z, P)
        V = (zP * z).sum(dim=1, keepdim=True)
        return V

    def lie_derivatives(self, x):
        # Compute LfV and LgV
        # Using discrete approximation from Koopman model:
        # z_dot = (A-I)z + Bu (assuming dt=1 in discrete steps for simplicity of direction,
        # or properly scaled by dt. Since CLF condition is generic, let's use the discrete difference direction)

        # Actually, let's stick to the prompt's continuous time interpretation.
        # "z_{t+1} = Az + Bu"
        # Continuous proxy: \dot{z} \approx (A - I) z + B u (normalized by dt if needed, but scale absorbs into c)

        z = self.koopman.lifting(x)
        P = self.get_P()

        # Gradient of V w.r.t z is 2 P z
        grad_V_z = 2 * torch.mm(z, P) # [B, lifted_dim]

        # LfV = grad_V_z * (A-I)z
        # LgV = grad_V_z * B

        A_minus_I = self.koopman.A - torch.eye(self.lifted_dim, device=x.device)
        drift = torch.mm(z, A_minus_I.t()) # [B, lifted_dim] (A-I)z

        LfV = (grad_V_z * drift).sum(dim=1, keepdim=True) # Dot product

        # LgV is [B, action_dim]
        # grad_V_z is [B, lifted_dim]
        # B is [lifted_dim, action_dim]
        # LgV_j = grad_V_z * B_col_j
        LgV = torch.mm(grad_V_z, self.koopman.B)

        return self.forward(x), LfV, LgV

class QPFilter(nn.Module):
    def __init__(self, action_dim, u_min, u_max):
        super(QPFilter, self).__init__()
        self.action_dim = action_dim
        self.u_min = u_min
        self.u_max = u_max

    def forward(self, u_nom, x, v_hat_model, c=0.1, soft_tau=0.01):
        # 1. Get derivatives
        V, LfV, LgV = v_hat_model.lie_derivatives(x)

        # 2. Constraints
        # Box: u_min, u_max
        # CLF: LfV + LgV * u <= -c * V  =>  LgV * u <= -c*V - LfV

        # For 1D action (as derived in prompt):
        # Intersect box with CLF half-space

        # Let constraint be: A_clf * u <= B_clf
        # A_clf = LgV, B_clf = -cV - LfV

        # If LgV > 0: u <= B_clf / A_clf
        # If LgV < 0: u >= B_clf / A_clf

        # Note: Prompt mentions "soft-min" over candidates.
        # Candidates: l, h, u_proj, u_switch, u_stat

        # Since implementation needs to be batched and differentiable, manual analytic solution for 1D is best.

        # Box limits
        l = torch.ones_like(u_nom) * self.u_min
        h = torch.ones_like(u_nom) * self.u_max

        # Apply CLF constraint to bounds
        A_clf = LgV
        B_clf = -c * V - LfV

        # Avoid division by zero
        mask_pos = (A_clf > 1e-6).float()
        mask_neg = (A_clf < -1e-6).float()

        # Upper bound candidates
        upper = B_clf / (A_clf + 1e-8)
        # Lower bound candidates
        lower = B_clf / (A_clf - 1e-8)

        # Update bounds
        # If A > 0, u <= upper. New h = min(h, upper)
        h_new = torch.min(h, torch.where(mask_pos > 0, upper, h + 1e9))

        # If A < 0, u >= lower. New l = max(l, lower)
        l_new = torch.max(l, torch.where(mask_neg > 0, lower, l - 1e9))

        # Ensure l <= h (if infeasible, clamp)
        # In soft-min logic, we might not strictly enforce feasibility if using relaxation,
        # but here we project u_nom to [l_new, h_new].

        # Wait, prompt defines a specific Soft Lagrangian approach in Section 10.
        # J(u) = (u - u_proj)^2 + p_delta * Delta(u)^2
        # It calculates candidates for specific optimization problem including slack.
        # Let's implement that exactly.

        # u_proj: u_nom projected to purely CBF/Box constraints (here just box since we didn't add extra CBF yet)
        u_proj = torch.clamp(u_nom, self.u_min, self.u_max)

        # Constants for CLF violation: Delta(u) = max(0, a*u + b)
        # a = LgV, b = LfV + cV
        a = LgV
        b = LfV + c * V

        p_delta = 10.0 # Softer penalty to allow swing up through barrier

        # Candidates
        candidates = []

        # 1. Box boundaries
        candidates.append(torch.ones_like(u_nom) * self.u_min)
        candidates.append(torch.ones_like(u_nom) * self.u_max)

        # 2. u_proj
        candidates.append(u_proj)

        # 3. Switch point: u = -b/a (where violation starts)
        u_switch = -b / (a + 1e-8)
        # Filter singularity or out of bounds?
        # The prompt says "finite candidate set".
        candidates.append(u_switch)

        # 4. Stationary point in violation region
        # u_stat = (u_proj - p * a * b) / (1 + p * a^2)
        u_stat = (u_proj - p_delta * a * b) / (1 + p_delta * a * a)
        candidates.append(u_stat)

        # Stack candidates: [batch, num_candidates, action_dim]
        # Assuming action_dim = 1
        cands = torch.stack(candidates, dim=1)

        # Compute Costs J(u) for each candidate
        # J(u) = (u - u_proj)^2 + p * max(0, au+b)^2

        # Clip candidates to box? The derivation assumes bounds are handled, but softmin usually picks valid ones.
        # However, if u_stat is outside box, it shouldn't be picked.
        # Let's clamp all candidates to [u_min, u_max] just in case, though u_switch might be outside.
        cands = torch.clamp(cands, self.u_min, self.u_max)

        # Broadcast a, b, u_proj
        # a: [B, 1] -> [B, 1, 1]
        a_exp = a.unsqueeze(1)
        b_exp = b.unsqueeze(1)
        u_proj_exp = u_proj.unsqueeze(1)

        viol = torch.relu(a_exp * cands + b_exp)
        cost = (cands - u_proj_exp).pow(2) + p_delta * viol.pow(2)

        # Softmin
        # w_i = exp(-J / tau) / sum(...)
        weights = F.softmax(-cost / soft_tau, dim=1)

        u_safe = (weights * cands).sum(dim=1)

        return u_safe
