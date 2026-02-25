import gym
import numpy as np
import torch
import os
import argparse
import utils
import TD3
from KoopmanTD3 import KoopmanTD3

# Evaluation function
def eval_policy(policy, env_name, seed, eval_episodes=10, is_koopman=False):
    eval_env = gym.make(env_name)
    eval_env.action_space.seed(seed + 100)

    avg_reward = 0.
    avg_violation = 0. # If we could measure it

    for i in range(eval_episodes):
        # Use reset(seed=...) for the first episode to seed the env
        if i == 0:
            state, _ = eval_env.reset(seed=seed + 100)
        else:
            state, _ = eval_env.reset()

        done = False
        while not done:
            action = policy.select_action(np.array(state))
            # New gym returns (state, reward, terminated, truncated, info)
            # Old gym returns (state, reward, done, info)
            # Gym 0.26 returns 5 values.
            res = eval_env.step(action)
            if len(res) == 5:
                state, reward, terminated, truncated, _ = res
                done = terminated or truncated
            else:
                state, reward, done, _ = res

            avg_reward += reward

    avg_reward /= eval_episodes

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
    print("---------------------------------------")
    return avg_reward

def run_experiment(agent_type, env_name, seed, max_timesteps, start_timesteps, batch_size, expl_noise):
    print(f"Running {agent_type} on {env_name} seed {seed}")

    env = gym.make(env_name)
    # env.seed(seed) # Removed for gym 0.26+
    env.action_space.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    if agent_type == "TD3":
        kwargs = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "max_action": max_action,
        }
        policy = TD3.TD3(**kwargs)
    elif agent_type == "KoopmanTD3":
        kwargs = {
            "state_dim": state_dim,
            "action_dim": action_dim,
            "max_action": max_action,
            "num_centers": 20, # Higher for better lifting
            "dt": 0.05,        # Pendulum-v1 dt
            "horizon": 5,
        }
        policy = KoopmanTD3(**kwargs)
    else:
        raise ValueError(f"Unknown agent type {agent_type}")

    replay_buffer = utils.ReplayBuffer(state_dim, action_dim)

    evaluations = [eval_policy(policy, env_name, seed)]

    # Gym 0.26 reset returns (obs, info)
    state, _ = env.reset(seed=seed)
    done = False
    episode_reward = 0
    episode_timesteps = 0
    episode_num = 0

    for t in range(int(max_timesteps)):

        episode_timesteps += 1

        # Select action
        if t < start_timesteps:
            action = env.action_space.sample()
        else:
            action = (
                policy.select_action(np.array(state))
                + np.random.normal(0, max_action * expl_noise, size=action_dim)
            ).clip(-max_action, max_action)

        # Perform action
        res = env.step(action)
        if len(res) == 5:
            next_state, reward, terminated, truncated, _ = res
            done = terminated or truncated
        else:
            next_state, reward, done, _ = res

        done_bool = float(done) if episode_timesteps < env._max_episode_steps else 0

        # Store data in replay buffer
        replay_buffer.add(state, action, next_state, reward, done_bool)

        state = next_state
        episode_reward += reward

        # Train agent
        if t >= start_timesteps:
            policy.train(replay_buffer, batch_size)

        if done:
            print(f"[{agent_type}] Total T: {t+1} Episode Num: {episode_num+1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f}")
            state, _ = env.reset()
            done = False
            episode_reward = 0
            episode_timesteps = 0
            episode_num += 1

        # Evaluate episode
        if (t + 1) % 1000 == 0:
            avg_rew = eval_policy(policy, env_name, seed)
            evaluations.append(avg_rew)
            np.save(f"./results/{agent_type}_{env_name}_{seed}", evaluations)

            if avg_rew > -300:
                print(f"!!! [{agent_type}] Standing Up / Solving Task! Avg Reward: {avg_rew:.2f} !!!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Pendulum-v1")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--steps", default=30000, type=int)
    parser.add_argument("--agent", default="all", type=str)
    args = parser.parse_args()

    if not os.path.exists("./results"):
        os.makedirs("./results")

    # Run TD3 for comparison
    if args.agent in ["all", "TD3"]:
        print("===== Running TD3 Baseline =====")
        run_experiment("TD3", args.env, args.seed, args.steps, 1000, 256, 0.1)

    # Run KoopmanTD3
    if args.agent in ["all", "KoopmanTD3"]:
        print("\n===== Running KoopmanTD3 (Our Method) =====")
        run_experiment("KoopmanTD3", args.env, args.seed, args.steps, 1000, 256, 0.1)
