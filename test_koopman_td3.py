import torch
import numpy as np
from KoopmanTD3 import KoopmanTD3

class MockReplayBuffer:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

    def sample(self, batch_size):
        state = torch.randn(batch_size, self.state_dim)
        action = torch.randn(batch_size, self.action_dim)
        next_state = torch.randn(batch_size, self.state_dim)
        reward = torch.randn(batch_size, 1)
        not_done = torch.ones(batch_size, 1)
        return state, action, next_state, reward, not_done

def test_koopman_td3():
    print("Testing KoopmanTD3...")

    state_dim = 3
    action_dim = 1
    max_action = 2.0

    agent = KoopmanTD3(state_dim, action_dim, max_action)

    replay_buffer = MockReplayBuffer(state_dim, action_dim)

    # Store initial weights to check for updates
    initial_actor_weights = list(agent.actor.parameters())[0].clone()
    initial_model_A = agent.world_model.A.clone()

    print("Training step...")
    agent.train(replay_buffer, batch_size=5)

    # Check if weights changed
    final_actor_weights = list(agent.actor.parameters())[0]
    final_model_A = agent.world_model.A

    if torch.equal(initial_actor_weights, final_actor_weights):
        print("Warning: Actor weights did not change!")
    else:
        print("Actor weights updated.")

    if torch.equal(initial_model_A, final_model_A):
        print("Warning: World Model A did not change!")
    else:
        print("World Model A updated.")

    # Test select_action
    state = np.random.randn(state_dim)
    action = agent.select_action(state)
    print(f"Action: {action}")
    assert action.shape == (action_dim,)

    print("KoopmanTD3 test passed!")

if __name__ == "__main__":
    test_koopman_td3()
