import torch
import numpy as np

class StandardScaler:
    def __init__(self):
        self.mean = 0.
        self.std = 1.
        self.n = 0

    def fit(self, data):
        """Calculates the mean and std of the data."""
        if self.n == 0:
            self.mean = np.mean(data, axis=0)
            self.std = np.std(data, axis=0)
        else:
            # Online update
            n_new = data.shape[0]
            mean_new = np.mean(data, axis=0)
            std_new = np.std(data, axis=0)
            
            n_total = self.n + n_new
            
            new_mean = (self.n * self.mean + n_new * mean_new) / n_total
            
            # Combine variances
            # https://stats.stackexchange.com/questions/55999/is-it-possible-to-compute-sample-variance-from-batch-statistics
            new_std = np.sqrt(
                (self.n * (self.std**2 + (self.mean - new_mean)**2) + 
                 n_new * (std_new**2 + (mean_new - new_mean)**2)) / n_total
            )
            self.mean = new_mean
            self.std = new_std

        self.std[self.std < 1e-12] = 1.0  # Avoid division by zero
        self.n += data.shape[0]

    def transform(self, data):
        """Normalizes the data using the calculated mean and std."""
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        """Reverts the normalization."""
        return data * self.std + self.mean

class FourierEncoder:
    """Fourier feature mapping for time encoding."""
    def __init__(self, embed_dim, scale=10.0):
        self.embed_dim = embed_dim
        self.scale = scale
        self.b = self.scale * torch.randn(self.embed_dim // 2)

    def __call__(self, t):
        # t has shape (batch_size, 1)
        self.b = self.b.to(t.device)
        phases = t * self.b
        return torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)


def get_push_loader(dataset, batch_size, shuffle=True):
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle
    )


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in batch])
        return np.array(states), np.array(actions), np.array(rewards), np.array(next_states), np.array(dones)

    def __len__(self):
        return len(self.buffer)