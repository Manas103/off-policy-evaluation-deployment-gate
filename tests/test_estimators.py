"""Reference-oracle tests for the two estimators, plus a direct check of doubly
robust's defining property: it stays (nearly) unbiased when the reward model is exact,
even though the importance weights are noisy, which is not true of naive replay."""
import numpy as np
import torch
from torch import nn

from ope.environment import (CLICK_BIAS, V7_BASE, W_CLICKBAIT_FATIGUE, W_CLICKBAIT_CLICK,
                              W_REL_CLICK, W_REL_VALUE, Environment)
from ope.estimators import doubly_robust, naive_replay
from ope.logging_pipeline import collect_logs
from ope.policies import SoftmaxPolicy, behavior_policy
from ope.reward_model import fit_reward_model


def _reference_naive_replay(env, policy, logs):
    """Independent, loop-based reimplementation of naive_replay: no numpy batching,
    walks one logged row at a time."""
    greedy = []
    for u in logs.user_idx:
        scores = policy.scores(env, np.array([u]))[0]
        greedy.append(int(np.argmax(scores)))
    total, count = 0.0, 0
    for a, g, r in zip(logs.action, greedy, logs.v7_reward):
        if a == g:
            total += r
            count += 1
    return total / count if count else float("nan")


def _reference_doubly_robust(env, policy, logs, model):
    """Independent, loop-based reimplementation of doubly_robust."""
    n_items = env.item_embed.shape[0]
    estimates = []
    for row in range(len(logs.user_idx)):
        u = logs.user_idx[row]
        a = logs.action[row]
        r = logs.v7_reward[row]
        p_behavior = logs.behavior_propensity[row]

        probs_row = policy.action_probs(env, np.array([u]))[0]
        p_target_logged = probs_row[a]
        iw = min(p_target_logged / p_behavior, 20.0)

        feat_logged = env.feature_matrix(np.array([u]), np.array([a]))
        with torch.no_grad():
            r_hat_logged = float(model(torch.tensor(feat_logged, dtype=torch.float32))[0])

        control_variate = 0.0
        for item in range(n_items):
            feat = env.feature_matrix(np.array([u]), np.array([item]))
            with torch.no_grad():
                r_hat = float(model(torch.tensor(feat, dtype=torch.float32))[0])
            control_variate += probs_row[item] * r_hat

        estimates.append(control_variate + iw * (r - r_hat_logged))
    return float(np.mean(estimates))


def test_naive_replay_matches_reference_oracle():
    env = Environment(seed=10)
    behavior = behavior_policy()
    logs = collect_logs(env, behavior, n_events=300, seed=11)
    policy = SoftmaxPolicy(clickbait_weight=0.4, temperature=0.08, name="probe")

    fast = naive_replay(env, policy, logs)
    slow = _reference_naive_replay(env, policy, logs)
    assert np.isclose(fast, slow, atol=1e-9)


def test_doubly_robust_matches_reference_oracle():
    env = Environment(seed=12)
    behavior = behavior_policy()
    logs = collect_logs(env, behavior, n_events=120, seed=13)
    model = fit_reward_model(env, logs.user_idx, logs.action, logs.v7_reward, epochs=50, seed=14)
    policy = SoftmaxPolicy(clickbait_weight=0.7, temperature=0.08, name="probe")

    fast = doubly_robust(env, policy, logs, model)
    slow = _reference_doubly_robust(env, policy, logs, model)
    assert np.isclose(fast, slow, atol=1e-6)


class _ExactRewardModel(nn.Module):
    """A reward 'model' that computes the environment's true v7 mean exactly from the
    same (relevance, clickbait, bias) features real reward models are trained on. Used
    only to isolate doubly robust's unbiasedness property from reward-model error."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rel, cb = x[:, 0], x[:, 1]
        return V7_BASE + W_REL_VALUE * rel - W_CLICKBAIT_FATIGUE * cb


def test_doubly_robust_nearly_unbiased_with_exact_reward_model():
    env = Environment(seed=20)
    behavior = behavior_policy()
    policy = SoftmaxPolicy(clickbait_weight=0.9, temperature=0.08, name="probe")
    model = _ExactRewardModel()

    true_mean = []
    rng = np.random.default_rng(0)
    user_idx = rng.integers(0, env.user_context.shape[0], size=200_000)
    action = policy.sample_action(env, user_idx, rng)
    true_mean = env.v7_mean(user_idx, action).mean()

    logs = collect_logs(env, behavior, n_events=20_000, seed=21)
    dr_est = doubly_robust(env, policy, logs, model)
    naive_est = naive_replay(env, policy, logs)

    assert abs(dr_est - true_mean) < 0.03
    assert abs(dr_est - true_mean) < abs(naive_est - true_mean)
