import argparse
import itertools
import gymnasium as gym
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from flow_mbpo_poc.sac.sac import SAC
from flow_mbpo_poc.sac.replay_memory import ReplayMemory
from flow_mbpo_poc.models.cfm_dynamics import CFMDynamicsModel
from flow_mbpo_poc.env.predict_env import PredictEnv
from flow_mbpo_poc.utils import StandardScaler


def train_model_epoch(model, loader, optimizer, device):
    model.train()
    for state, action, reward, next_state in loader:
        state = state.to(device)
        action = action.to(device)
        reward = reward.to(device)
        next_state = next_state.to(device)

        loss = model.loss(state, action, next_state, reward)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Environment and Agent Setup ---
    env = gym.make(args.env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = SAC(state_dim, env.action_space, args, device=device)
    
    env_replay_buffer = ReplayMemory(args.replay_size)
    model_replay_buffer = ReplayMemory(args.replay_size) # For SAC agent

    # --- Dynamics Model Setup ---
    dynamics_model = CFMDynamicsModel(
        state_dim=state_dim,
        action_dim=action_dim,
        num_ensemble=args.num_ensemble,
        device=device
    )
    model_optimizer = torch.optim.AdamW(dynamics_model.parameters(), lr=args.model_lr, weight_decay=0.01)
    predict_env = PredictEnv(dynamics_model, args.env_name, device)

    # --- Scalers for Normalization ---
    state_scaler = StandardScaler()
    action_scaler = StandardScaler()
    reward_scaler = StandardScaler()

    # --- Main Training Loop ---
    total_numsteps = 0
    updates = 0

    for i_episode in itertools.count(1):
        episode_reward = 0
        episode_steps = 0
        done = False
        state, _ = env.reset()

        # --- Collect Real Experience ---
        while not done:
            if args.start_steps > total_numsteps:
                action = env.action_space.sample()  # Random actions at the beginning
            else:
                action = agent.select_action(state)

            if len(env_replay_buffer) > args.model_train_freq:
                # --- Train Dynamics Model ---
                if total_numsteps % args.model_train_freq == 0:
                    s, a, r, ns, _ = env_replay_buffer.sample_all_torch(device)
                    
                    # Fit scalers with all env data
                    state_scaler.fit(s.cpu().numpy())
                    action_scaler.fit(a.cpu().numpy())
                    reward_scaler.fit(r.cpu().numpy().reshape(-1, 1))

                    # Normalize for model training
                    norm_s = state_scaler.transform(s)
                    norm_a = action_scaler.transform(a)
                    norm_r = reward_scaler.transform(r.reshape(-1, 1))
                    norm_ns = state_scaler.transform(ns)

                    dataset = TensorDataset(norm_s, norm_a, norm_r, norm_ns)
                    loader = DataLoader(dataset, batch_size=args.model_batch_size, shuffle=True)

                    print("Training dynamics model...")
                    for _ in range(args.model_epochs):
                        train_model_epoch(dynamics_model, loader, model_optimizer, device)

                # --- Generate Model Rollouts ---
                if total_numsteps % args.rollout_freq == 0 and total_numsteps > args.start_steps:
                    print("Generating model rollouts...")
                    # Sample initial states from the environment replay buffer
                    initial_states, _, _, _, _ = env_replay_buffer.sample(args.rollout_batch_size)
                    
                    current_states = torch.from_numpy(initial_states).float().to(device)
                    for i in range(args.rollout_length):
                        actions = agent.select_action(current_states.cpu().numpy())
                        actions = torch.from_numpy(actions).float().to(device)

                        next_states_pred, rewards_pred, dones_pred, _ = predict_env.step(
                            current_states, actions, state_scaler, action_scaler, reward_scaler
                        )
                        
                        # Push to model replay buffer for SAC
                        for s_i, a_i, r_i, ns_i, d_i in zip(current_states, actions, rewards_pred, next_states_pred, dones_pred):
                            if not d_i: # Only add if the rollout is not terminated by disagreement
                                model_replay_buffer.push(s_i.cpu().numpy(), a_i.cpu().numpy(), r_i.item(), ns_i.cpu().numpy(), False)

                        # Filter out states where the rollout was terminated
                        non_terminated_mask = torch.from_numpy(~dones_pred).to(device)
                        if non_terminated_mask.sum() == 0:
                            break # All rollouts terminated
                        current_states = next_states_pred[non_terminated_mask]

            # --- SAC Policy Update ---
            if len(env_replay_buffer) > args.batch_size and len(model_replay_buffer) > args.batch_size:
                for i in range(args.updates_per_step):
                    # Sample from both buffers
                    env_batch = env_replay_buffer.sample(args.batch_size // 2)
                    model_batch = model_replay_buffer.sample(args.batch_size // 2)
                    
                    batch = [np.concatenate((env_part, model_part), axis=0) for env_part, model_part in zip(env_batch, model_batch)]
                    
                    agent.update_parameters(batch, updates)
                    updates += 1

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_numsteps += 1
            episode_steps += 1
            episode_reward += reward

            env_replay_buffer.push(state, action, reward, next_state, float(done))
            state = next_state

        if total_numsteps > args.num_steps:
            break

        print(f"Episode: {i_episode}, total numsteps: {total_numsteps}, episode steps: {episode_steps}, reward: {round(episode_reward, 2)}")

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Flow-MBPO')
    parser.add_argument('--env-name', default="HalfCheetah-v4",
                        help='Mujoco Gym environment (default: HalfCheetah-v4)')
    parser.add_argument('--seed', type=int, default=123456, help='random seed')
    parser.add_argument('--start_steps', type=int, default=5000, help='Steps to take random actions')
    parser.add_argument('--replay_size', type=int, default=1000000, help='size of replay buffer')
    parser.add_argument('--num_steps', type=int, default=300000, help='maximum number of steps')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    parser.add_argument('--updates_per_step', type=int, default=20, help='model updates per simulator step')
    parser.add_argument('--lr', type=float, default=0.0003, help='learning rate')
    parser.add_argument('--gamma', type=float, default=0.99, help='discount factor')
    parser.add_argument('--tau', type=float, default=0.005, help='target smoothing coefficient')
    parser.add_argument('--alpha', type=float, default=0.2, help='Temperature parameter α determines the relative importance of the entropy term against the reward')
    parser.add_argument('--policy', default="Gaussian", help='Policy Type: Gaussian or Deterministic')
    parser.add_argument('--target_update_interval', type=int, default=1, help='Value target update per no. of updates')
    parser.add_argument('--automatic_entropy_tuning', type=bool, default=True, help='Automaically adjust α')
    parser.add_argument('--hidden_size', type=int, default=256, help='hidden size of networks')

    # Model-based specific args
    parser.add_argument('--num_ensemble', type=int, default=5, help='Number of models in the ensemble')
    parser.add_argument('--model_lr', type=float, default=3e-4, help='learning rate for dynamics model')
    parser.add_argument('--model_train_freq', type=int, default=1000, help='Frequency of training dynamics model')
    parser.add_argument('--model_epochs', type=int, default=30, help='Epochs to train dynamics model')
    parser.add_argument('--model_batch_size', type=int, default=1024, help='Batch size for model training')
    parser.add_argument('--rollout_freq', type=int, default=1000, help='Frequency of generating model rollouts')
    parser.add_argument('--rollout_batch_size', type=int, default=20000, help='Number of initial states for rollouts')
    parser.add_argument('--rollout_length', type=int, default=1, help='Length of model rollouts')

    args = parser.parse_args()
    main(args)