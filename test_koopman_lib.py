import torch
from koopman_lib import WendlandKernel, KoopmanWorldModel, TorchKoopmanVHat, QPFilter

def test_koopman_lib():
    print("Testing Koopman Library...")

    state_dim = 3
    action_dim = 1
    num_centers = 10
    batch_size = 5

    # 1. Test WendlandKernel
    print("Testing WendlandKernel...")
    kernel = WendlandKernel(state_dim, num_centers)
    x = torch.randn(batch_size, state_dim)
    z = kernel(x)
    print(f"x shape: {x.shape}, z shape: {z.shape}")
    assert z.shape == (batch_size, state_dim + num_centers)

    # 2. Test KoopmanWorldModel
    print("Testing KoopmanWorldModel...")
    model = KoopmanWorldModel(state_dim, num_centers, action_dim)
    u = torch.randn(batch_size, action_dim)
    x_next_hat, z, z_next = model(x, u)
    print(f"x_next_hat shape: {x_next_hat.shape}")
    print(f"z shape: {z.shape}")
    print(f"z_next shape: {z_next.shape}")
    assert x_next_hat.shape == (batch_size, state_dim)
    assert z.shape == (batch_size, state_dim + num_centers)
    assert z_next.shape == (batch_size, state_dim + num_centers)

    # Test loss
    x_real_next = torch.randn(batch_size, state_dim)
    loss = model.loss(x, u, x_real_next)
    print(f"Loss: {loss.item()}")

    # 3. Test TorchKoopmanVHat
    print("Testing TorchKoopmanVHat...")
    v_hat = TorchKoopmanVHat(model)
    V = v_hat(x)
    print(f"V shape: {V.shape}")
    assert V.shape == (batch_size, 1)

    V_val, LfV, LgV = v_hat.lie_derivatives(x)
    print(f"LfV shape: {LfV.shape}, LgV shape: {LgV.shape}")
    assert LfV.shape == (batch_size, 1)
    assert LgV.shape == (batch_size, action_dim)

    # 4. Test QPFilter
    print("Testing QPFilter...")
    qp = QPFilter(action_dim, u_min=-2.0, u_max=2.0)
    u_nom = torch.randn(batch_size, action_dim)
    u_safe = qp(u_nom, x, v_hat)
    print(f"u_nom: {u_nom}")
    print(f"u_safe: {u_safe}")
    assert u_safe.shape == (batch_size, action_dim)

    # Check bounds
    assert (u_safe <= 2.0 + 1e-5).all()
    assert (u_safe >= -2.0 - 1e-5).all()

    print("All tests passed!")

if __name__ == "__main__":
    test_koopman_lib()
