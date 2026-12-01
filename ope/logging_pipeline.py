"""Builds one logged dataset under the behavior policy: the only data any estimator
below is allowed to see. Ground truth (environment.py rollouts) is never passed in."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .environment import Environment
from .policies import SoftmaxPolicy


@dataclass
class LoggedData:
    user_idx: np.ndarray
    action: np.ndarray
    behavior_propensity: np.ndarray
    click_reward: np.ndarray
    v7_reward: np.ndarray


def collect_logs(env: Environment, behavior: SoftmaxPolicy, n_events: int, seed: int) -> LoggedData:
    rng = np.random.default_rng(seed)
    user_idx = rng.integers(0, env.user_context.shape[0], size=n_events)
    action = behavior.sample_action(env, user_idx, rng)
    propensity = behavior.propensity(env, user_idx, action)
    click = env.sample_click(user_idx, action, rng)
    v7 = env.sample_v7(user_idx, action, rng)
    return LoggedData(user_idx, action, propensity, click, v7)
