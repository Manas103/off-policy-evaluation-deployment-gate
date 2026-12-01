"""The known ground truth: large-sample Monte Carlo rollouts against the environment's
exact reward functions. This is the only place "true value" is computed, and nothing
upstream of it (the estimators) is allowed to call it."""
from __future__ import annotations

import numpy as np

from .environment import Environment
from .policies import SoftmaxPolicy

N_ROLLOUT = 400_000


def true_value(env: Environment, policy: SoftmaxPolicy, seed: int, n_rollout: int = N_ROLLOUT) -> dict:
    rng = np.random.default_rng(seed)
    user_idx = rng.integers(0, env.user_context.shape[0], size=n_rollout)
    action = policy.sample_action(env, user_idx, rng)
    click_mean = float(env.click_prob(user_idx, action).mean())
    v7_mean = float(env.v7_mean(user_idx, action).mean())
    return {"click": click_mean, "v7": v7_mean}
