import numpy as np

from ope.environment import Environment
from ope.policies import behavior_policy, candidate_policies, comparison_pairs, incumbent_policy


def test_action_probs_sum_to_one():
    env = Environment(seed=1)
    policy = behavior_policy()
    user_idx = np.arange(0, 50)
    probs = policy.action_probs(env, user_idx)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_propensity_matches_action_probs():
    env = Environment(seed=2)
    policy = incumbent_policy()
    user_idx = np.arange(0, 30)
    probs = policy.action_probs(env, user_idx)
    item_idx = np.argmax(probs, axis=1)
    prop = policy.propensity(env, user_idx, item_idx)
    assert np.allclose(prop, probs[np.arange(30), item_idx])


def test_greedy_action_is_highest_scoring():
    env = Environment(seed=3)
    policy = candidate_policies(1)[0]
    user_idx = np.arange(0, 40)
    scores = policy.scores(env, user_idx)
    greedy = policy.greedy_action(env, user_idx)
    assert np.all(scores[np.arange(40), greedy] == scores.max(axis=1))


def test_higher_clickbait_weight_favors_higher_clickbait_items_on_average():
    env = Environment(seed=4)
    low = candidate_policies(12)[0]
    high = candidate_policies(12)[-1]
    user_idx = np.arange(0, 500)
    low_actions = low.greedy_action(env, user_idx)
    high_actions = high.greedy_action(env, user_idx)
    assert env.item_clickbait[high_actions].mean() > env.item_clickbait[low_actions].mean()


def test_comparison_pairs_are_close_calls():
    pairs = comparison_pairs(n_pairs=12, seed=7)
    assert len(pairs) == 12
    for a, b in pairs:
        assert abs(a.clickbait_weight - b.clickbait_weight) <= 0.3
        assert a.name != b.name
