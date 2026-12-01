import numpy as np

from ope.environment import N_ITEMS, N_USERS, Environment


def test_contexts_normalized():
    env = Environment(seed=1)
    assert np.allclose(np.linalg.norm(env.user_context, axis=1), 1.0, atol=1e-6)
    assert np.allclose(np.linalg.norm(env.item_embed, axis=1), 1.0, atol=1e-6)


def test_click_prob_bounded():
    env = Environment(seed=2)
    u = np.arange(0, N_USERS, 97)
    i = np.arange(0, N_ITEMS, 7) % N_ITEMS
    i = i[: len(u)]
    p = env.click_prob(u, i)
    assert np.all((p >= 0.0) & (p <= 1.0))


def test_v7_mean_increases_with_relevance_fixed_clickbait():
    env = Environment(seed=3)
    user_idx = np.array([0, 0, 0])
    item_idx = np.array([5, 5, 5])
    rel = env.relevance(user_idx, item_idx)
    base = env.v7_mean(user_idx, item_idx)
    bumped_rel = rel + 1.0
    manual = 1.2 + 1.8 * bumped_rel - 2.4 * env.item_clickbait[item_idx]
    assert np.all(manual > base)


def test_sample_v7_unbiased_against_mean():
    env = Environment(seed=4)
    rng = np.random.default_rng(0)
    user_idx = np.full(20000, 3)
    item_idx = np.full(20000, 10)
    samples = env.sample_v7(user_idx, item_idx, rng)
    mean = env.v7_mean(user_idx, item_idx)[0]
    assert abs(samples.mean() - mean) < 0.02


def test_sample_click_matches_prob_at_scale():
    env = Environment(seed=5)
    rng = np.random.default_rng(1)
    user_idx = np.full(50000, 7)
    item_idx = np.full(50000, 20)
    clicks = env.sample_click(user_idx, item_idx, rng)
    true_p = env.click_prob(user_idx, item_idx)[0]
    assert abs(clicks.mean() - true_p) < 0.01
