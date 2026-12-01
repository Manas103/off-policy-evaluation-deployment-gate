"""A simulated logged-bandit recommendation environment with a known ground truth.

Nothing here is real user data. Users and items are synthetic vectors drawn from a
fixed-seed generator; the reward functions below are the only source of truth in the
whole repository, which is what makes "known ground truth" an honest claim: any
policy's true value is whatever large-sample Monte Carlo rollout against these exact
functions converges to, not an estimate of something external.
"""
from __future__ import annotations

import numpy as np

N_USERS = 2000
N_ITEMS = 300
CONTEXT_DIM = 8

# Reward-model coefficients. Relevance (cosine similarity between a user's context and
# an item's embedding) drives both immediate clicks and long-term value positively.
# Clickbait drives immediate clicks up and 7-session value down (fatigue), which is the
# single structural fact that makes immediate-click and 7-session-value rankings able to
# disagree at all.
W_REL_CLICK = 2.1
W_CLICKBAIT_CLICK = 1.6
CLICK_BIAS = -1.0

V7_BASE = 1.2
W_REL_VALUE = 1.8
W_CLICKBAIT_FATIGUE = 2.4
V7_NOISE_STD = 0.6


class Environment:
    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.user_context = rng.normal(size=(N_USERS, CONTEXT_DIM))
        self.user_context /= np.linalg.norm(self.user_context, axis=1, keepdims=True)
        self.item_embed = rng.normal(size=(N_ITEMS, CONTEXT_DIM))
        self.item_embed /= np.linalg.norm(self.item_embed, axis=1, keepdims=True)
        self.item_clickbait = rng.uniform(0.0, 1.0, size=N_ITEMS)
        self.rng = rng

    def relevance(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        return np.sum(self.user_context[user_idx] * self.item_embed[item_idx], axis=-1)

    def click_prob(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        rel = self.relevance(user_idx, item_idx)
        cb = self.item_clickbait[item_idx]
        z = W_REL_CLICK * rel + W_CLICKBAIT_CLICK * cb + CLICK_BIAS
        return 1.0 / (1.0 + np.exp(-z))

    def v7_mean(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Expected incremental 7-session value. Deliberately unclipped: a bad enough
        recommendation (high clickbait, low relevance) can carry real negative value
        (session abandonment), and clipping the mean but not matching that in the
        logged samples below was a real bug caught during this build (see README
        Findings): it censored the logged reward asymmetrically by item, biasing the
        reward model and both estimators upward for high-clickbait items specifically,
        which looked like "doubly robust barely beats naive" until it was fixed."""
        rel = self.relevance(user_idx, item_idx)
        cb = self.item_clickbait[item_idx]
        return V7_BASE + W_REL_VALUE * rel - W_CLICKBAIT_FATIGUE * cb

    def sample_click(self, user_idx: np.ndarray, item_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        p = self.click_prob(user_idx, item_idx)
        return (rng.uniform(size=p.shape) < p).astype(np.float64)

    def sample_v7(self, user_idx: np.ndarray, item_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mean = self.v7_mean(user_idx, item_idx)
        noise = rng.normal(0.0, V7_NOISE_STD, size=mean.shape)
        return mean + noise

    def feature_matrix(self, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        """Features a reward model is allowed to see: relevance and clickbait, not the
        hidden coefficients above."""
        rel = self.relevance(user_idx, item_idx)
        cb = self.item_clickbait[item_idx]
        return np.stack([rel, cb, np.ones_like(rel)], axis=-1)
