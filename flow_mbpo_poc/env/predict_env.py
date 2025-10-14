import torch
import numpy as np

class PredictEnv:
    def __init__(self, model, env_name, device):
        self.model = model
        self.env_name = env_name
        self.device = device

    def step(self, state, action, state_scaler, action_scaler, reward_scaler, disagreement_threshold=0.9):
        """
        Performs a single step in the virtual environment.
        Returns the predicted next state and reward, and a done signal.
        The done signal indicates if the rollout should be terminated due to high model disagreement.
        """
        # Normalize inputs
        norm_state = state_scaler.transform(state)
        norm_action = action_scaler.transform(action)

        # Generate samples from the ensemble
        # Shape: (num_ensemble, batch_size, dim)
        norm_next_states, norm_rewards = self.model.generate_samples(norm_state, norm_action)

        # Calculate disagreement (epistemic uncertainty)
        # We compute the variance across the ensemble predictions
        # High variance means the models disagree, so we are uncertain.
        disagreement = torch.mean(torch.var(norm_next_states, dim=0), dim=-1) # Mean variance across state dimensions
        
        # Select one model at random for the actual transition
        # This is the standard MBPO approach
        model_idx = np.random.randint(0, self.model.num_ensemble)
        norm_next_state = norm_next_states[model_idx]
        norm_reward = norm_rewards[model_idx]

        # De-normalize outputs
        next_state = state_scaler.inverse_transform(norm_next_state)
        reward = reward_scaler.inverse_transform(norm_reward)

        # The 'done' signal for the virtual rollout
        # If disagreement is above a certain threshold, we terminate the rollout for that state.
        # Note: This requires handling a batch of dones.
        done = (disagreement > disagreement_threshold).cpu().numpy()

        # The reward should be a scalar for gym-like envs, but here we handle batches
        return next_state, reward, done, {}