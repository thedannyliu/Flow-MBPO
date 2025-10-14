import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from flow_mbpo_poc.utils import FourierEncoder

class VectorFieldNet(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=256, time_embed_dim=32):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.time_embed_dim = time_embed_dim
        
        # x_dim = delta_s + r = state_dim + 1
        x_dim = state_dim + 1
        
        self.time_encoder = FourierEncoder(embed_dim=time_embed_dim)
        
        self.net = nn.Sequential(
            nn.Linear(x_dim + time_embed_dim + state_dim + action_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, x_dim)
        )

    def forward(self, x_t, t, state, action):
        t_embed = self.time_encoder(t)
        net_input = torch.cat([x_t, t_embed, state, action], dim=-1)
        return self.net(net_input)

class CFMDynamicsModel(nn.Module):
    def __init__(self,
                 state_dim,
                 action_dim,
                 num_ensemble=5,
                 hidden_size=256,
                 time_embed_dim=32,
                 device='cpu'):
        super().__init__()
        self.num_ensemble = num_ensemble
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device

        self.models = nn.ModuleList([
            VectorFieldNet(state_dim, action_dim, hidden_size, time_embed_dim)
            for _ in range(num_ensemble)
        ])
        
        self.to(device)

    def loss(self, state, action, next_state, reward):
        """
        Conditional Flow Matching Loss
        x1 = (delta_s, r)
        """
        delta_s = next_state - state
        # reward is already (batch, 1), reshape to (batch,)
        x1 = torch.cat([delta_s, reward.reshape(-1, 1)], dim=-1)
        
        batch_size, x_dim = x1.shape
        
        # Sample time and noise
        t = torch.rand(batch_size, 1, device=self.device)
        x0 = torch.randn_like(x1)
        
        # Interpolate
        xt = (1 - t) * x0 + t * x1
        
        # Target vector field
        u_target = x1 - x0
        
        total_loss = 0
        for model in self.models:
            u_pred = model(xt, t, state, action)
            loss = F.mse_loss(u_pred, u_target)
            total_loss += loss
            
        return total_loss / self.num_ensemble

    @torch.no_grad()
    def generate_samples(self, state, action, n_integration_steps=4):
        """
        Generate next state and reward using an ODE solver (Heun's method).
        This generates one sample per (state, action) pair for each model in the ensemble.
        """
        batch_size = state.shape[0]
        x_dim = self.state_dim + 1
        
        # Sample initial noise for all models
        x0 = torch.randn(self.num_ensemble, batch_size, x_dim, device=self.device)
        
        # Reshape state and action for broadcasting
        s_exp = state.unsqueeze(0).expand(self.num_ensemble, -1, -1)
        a_exp = action.unsqueeze(0).expand(self.num_ensemble, -1, -1)
        
        dt = 1.0 / n_integration_steps
        xt = x0
        
        for i in range(n_integration_steps):
            t = torch.full((self.num_ensemble, batch_size, 1), i * dt, device=self.device)
            
            # Heun's method
            # 1. Corrector step
            v_pred = self._forward_ensemble(xt, t, s_exp, a_exp)
            x_next_euler = xt + v_pred * dt
            
            # 2. Predictor step
            t_next = torch.full((self.num_ensemble, batch_size, 1), (i + 1) * dt, device=self.device)
            v_next_pred = self._forward_ensemble(x_next_euler, t_next, s_exp, a_exp)
            
            # 3. Average gradients
            v_avg = 0.5 * (v_pred + v_next_pred)
            xt = xt + v_avg * dt
            
        # xt is now x1
        x1 = xt
        
        delta_s = x1[..., :self.state_dim]
        reward = x1[..., self.state_dim:]
        
        next_state = state.unsqueeze(0) + delta_s
        
        return next_state, reward

    def _forward_ensemble(self, xt, t, state, action):
        # xt, state, action are shaped (num_ensemble, batch_size, dim)
        # t is shaped (num_ensemble, batch_size, 1)
        
        # Flatten for batch processing
        num_ensemble, batch_size, x_dim = xt.shape
        _, _, s_dim = state.shape
        _, _, a_dim = action.shape

        xt_flat = xt.view(-1, x_dim)
        t_flat = t.view(-1, 1)
        s_flat = state.view(-1, s_dim)
        a_flat = action.view(-1, a_dim)
        
        # Process each model on its corresponding part of the batch
        all_preds = []
        for i, model in enumerate(self.models):
            start_idx = i * batch_size
            end_idx = (i + 1) * batch_size
            pred = model(xt_flat[start_idx:end_idx], 
                         t_flat[start_idx:end_idx], 
                         s_flat[start_idx:end_idx], 
                         a_flat[start_idx:end_idx])
            all_preds.append(pred)
            
        # Stack and reshape back to (num_ensemble, batch_size, x_dim)
        u_pred_flat = torch.cat(all_preds, dim=0)
        return u_pred_flat.view(num_ensemble, batch_size, -1)