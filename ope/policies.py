"""Softmax recommendation policies over the full item catalog.

Every policy scores every item for a user as relevance + clickbait_weight * clickbait,
then turns scores into a probability distribution with a softmax temperature. Full
support (every action has nonzero probability under every policy) is what makes the
off-policy evaluation problem well posed at all; a hard top-1 policy would have zero
overlap with the logging policy almost everywhere.
"""
from __future__ import annotations

import numpy as np

from .environment import Environment


class SoftmaxPolicy:
    def __init__(self, clickbait_weight: float, temperature: float, name: str):
        self.clickbait_weight = clickbait_weight
        self.temperature = temperature
        self.name = name

    def scores(self, env: Environment, user_idx: np.ndarray) -> np.ndarray:
        """Returns (len(user_idx), N_ITEMS) scores for every item."""
        rel = env.user_context[user_idx] @ env.item_embed.T
        return rel + self.clickbait_weight * env.item_clickbait[None, :]

    def action_probs(self, env: Environment, user_idx: np.ndarray) -> np.ndarray:
        z = self.scores(env, user_idx) / self.temperature
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def propensity(self, env: Environment, user_idx: np.ndarray, item_idx: np.ndarray) -> np.ndarray:
        probs = self.action_probs(env, user_idx)
        return probs[np.arange(len(user_idx)), item_idx]

    def greedy_action(self, env: Environment, user_idx: np.ndarray) -> np.ndarray:
        return np.argmax(self.scores(env, user_idx), axis=1)

    def sample_action(self, env: Environment, user_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        probs = self.action_probs(env, user_idx)
        cdf = np.cumsum(probs, axis=1)
        u = rng.uniform(size=(len(user_idx), 1))
        return (u < cdf).argmax(axis=1)


def behavior_policy() -> SoftmaxPolicy:
    """The policy actually serving traffic and being logged: a moderate clickbait
    weight with a high temperature, exploring broadly enough to give every candidate
    policy below real (if sometimes thin) support."""
    return SoftmaxPolicy(clickbait_weight=0.6, temperature=0.35, name="behavior")


def incumbent_policy() -> SoftmaxPolicy:
    """The currently deployed policy: moderately quality-leaning, near-deterministic.
    Its true value sits inside the candidate sweep's range on purpose, so several of
    the 12 candidate-vs-incumbent calls are genuinely close rather than lopsided."""
    return SoftmaxPolicy(clickbait_weight=0.55, temperature=0.08, name="incumbent")


def candidate_policies(n: int = 12) -> list[SoftmaxPolicy]:
    """12 candidate deployment policies sweeping from quality-leaning to clickbait-
    leaning, each a deployment-gate decision: should this replace the incumbent. Used
    for the click-vs-value disagreement and value-estimate error metrics."""
    weights = np.linspace(0.0, 1.4, n)
    return [
        SoftmaxPolicy(clickbait_weight=float(w), temperature=0.08, name=f"candidate_{i:02d}_w{w:.2f}")
        for i, w in enumerate(weights)
    ]


def comparison_pairs(n_pairs: int = 12, seed: int = 7) -> list[tuple[SoftmaxPolicy, SoftmaxPolicy]]:
    """12 independent pairwise deployment-gate decisions ("does A or B win"). Each pair
    is drawn with a deliberately small clickbait-weight gap (a real toss-up, which is
    the only case a gate is actually needed for; a wide gap is not a decision anyone
    needs an estimator to make). Independent random anchor points, not one monotone
    sweep against a fixed incumbent, so the comparison is not always between the same
    two points on the same curve."""
    rng = np.random.default_rng(seed)
    pairs = []
    for i in range(n_pairs):
        anchor = rng.uniform(0.1, 1.2)
        delta = rng.uniform(0.08, 0.25) * rng.choice([-1.0, 1.0])
        w_a, w_b = anchor, float(np.clip(anchor + delta, 0.0, 1.4))
        temp_a, temp_b = rng.uniform(0.07, 0.1, size=2)
        a = SoftmaxPolicy(clickbait_weight=float(w_a), temperature=float(temp_a), name=f"pair{i:02d}_a_w{w_a:.2f}")
        b = SoftmaxPolicy(clickbait_weight=float(w_b), temperature=float(temp_b), name=f"pair{i:02d}_b_w{w_b:.2f}")
        pairs.append((a, b))
    return pairs
