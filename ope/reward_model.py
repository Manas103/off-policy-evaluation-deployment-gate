"""A small PyTorch regression model used only by the doubly robust estimator.

It is trained on the logged (feature, v7_reward) pairs and never sees the environment's
hidden coefficients, propensities, or the ground-truth reward functions directly. Doubly
robust estimation only needs this model to be a reasonable denoiser, not exact; the
"doubly robust" property is that the estimator stays unbiased even when this model is
wrong, as long as the propensities are right.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .environment import Environment


class RewardRegressor(nn.Module):
    def __init__(self, in_dim: int = 3, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_reward_model(env: Environment, user_idx: np.ndarray, action: np.ndarray, v7_reward: np.ndarray,
                      epochs: int = 1500, lr: float = 3e-3, seed: int = 0) -> RewardRegressor:
    torch.manual_seed(seed)
    features = env.feature_matrix(user_idx, action)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(v7_reward, dtype=torch.float32)
    model = RewardRegressor(in_dim=features.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_reward(model: RewardRegressor, env: Environment, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
    features = env.feature_matrix(user_idx, item_idx)
    with torch.no_grad():
        x = torch.tensor(features, dtype=torch.float32)
        return model(x).numpy()


def predict_reward_all_items(model: RewardRegressor, env: Environment, user_idx: np.ndarray) -> np.ndarray:
    """Returns (len(user_idx), N_ITEMS) predicted reward for every item, needed by the
    doubly robust estimator's full-action-space control-variate term."""
    n_items = env.item_embed.shape[0]
    preds = np.zeros((len(user_idx), n_items), dtype=np.float64)
    for item in range(n_items):
        item_idx = np.full(len(user_idx), item)
        preds[:, item] = predict_reward(model, env, user_idx, item_idx)
    return preds
