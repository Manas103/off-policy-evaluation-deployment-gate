import numpy as np

from ope.environment import Environment
from ope.logging_pipeline import collect_logs
from ope.policies import behavior_policy
from ope.reward_model import fit_reward_model, predict_reward, predict_reward_all_items


def test_reward_model_correlates_with_true_mean():
    env = Environment(seed=30)
    behavior = behavior_policy()
    logs = collect_logs(env, behavior, n_events=8000, seed=31)
    model = fit_reward_model(env, logs.user_idx, logs.action, logs.v7_reward, epochs=400, seed=32)
    pred = predict_reward(model, env, logs.user_idx, logs.action)
    true_mean = env.v7_mean(logs.user_idx, logs.action)
    corr = np.corrcoef(pred, true_mean)[0, 1]
    assert corr > 0.95


def test_predict_reward_all_items_matches_per_item_calls():
    env = Environment(seed=33)
    behavior = behavior_policy()
    logs = collect_logs(env, behavior, n_events=500, seed=34)
    model = fit_reward_model(env, logs.user_idx, logs.action, logs.v7_reward, epochs=50, seed=35)
    user_idx = np.arange(0, 10)
    all_items = predict_reward_all_items(model, env, user_idx)
    for item in (0, 5, 299):
        direct = predict_reward(model, env, user_idx, np.full(len(user_idx), item))
        assert np.allclose(all_items[:, item], direct, atol=1e-6)
