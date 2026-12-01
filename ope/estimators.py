"""Two ways to estimate a candidate policy's value from one logged dataset, neither of
which is allowed to see the environment's ground truth.

naive_replay is the classic "replay method" (Li et al. 2011): among logged events whose
played action matches what the policy under evaluation would have greedily served,
average the observed reward. It applies no propensity correction at all, so it inherits
whatever bias the behavior policy's own action distribution has on that matched slice.

doubly_robust is the standard DR estimator: a reward-model term over the full action
space (what the policy would see on average if the reward model were exact) corrected by
an inverse-propensity-weighted residual on the one action actually logged (what actually
happened, reweighted back to what the target policy would have seen). It stays unbiased
if either the reward model or the logged propensities are right, not just when both are.
"""
from __future__ import annotations

import numpy as np

from .environment import Environment
from .logging_pipeline import LoggedData
from .policies import SoftmaxPolicy
from .reward_model import RewardRegressor, predict_reward, predict_reward_all_items


def naive_replay(env: Environment, policy: SoftmaxPolicy, logs: LoggedData) -> float:
    greedy = policy.greedy_action(env, logs.user_idx)
    matched = logs.action == greedy
    if matched.sum() == 0:
        return float("nan")
    return float(logs.v7_reward[matched].mean())


def doubly_robust(env: Environment, policy: SoftmaxPolicy, logs: LoggedData, model: RewardRegressor,
                   clip: float = 20.0) -> float:
    target_propensity = policy.propensity(env, logs.user_idx, logs.action)
    importance_weight = np.clip(target_propensity / logs.behavior_propensity, 0.0, clip)
    reward_hat_logged = predict_reward(model, env, logs.user_idx, logs.action)
    correction = importance_weight * (logs.v7_reward - reward_hat_logged)

    reward_hat_all = predict_reward_all_items(model, env, logs.user_idx)
    action_probs = policy.action_probs(env, logs.user_idx)
    control_variate = np.sum(action_probs * reward_hat_all, axis=1)

    return float(np.mean(control_variate + correction))
