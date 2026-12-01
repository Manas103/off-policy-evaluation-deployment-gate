import numpy as np

from ope.environment import Environment
from ope.ground_truth import true_value
from ope.policies import behavior_policy, comparison_pairs


def test_true_value_converges_with_more_rollouts():
    env = Environment(seed=40)
    policy = behavior_policy()
    small = true_value(env, policy, seed=1, n_rollout=2000)
    large = true_value(env, policy, seed=2, n_rollout=400_000)
    # both estimate the same quantity; the large-sample one is the "known ground truth"
    # used everywhere else, so it should be close to the small one but with much less
    # variance across independent seeds
    reps = [true_value(env, policy, seed=s, n_rollout=400_000)["v7"] for s in range(3)]
    assert np.std(reps) < 0.01
    assert abs(small["v7"] - large["v7"]) < 0.2


def test_gate_experiment_end_to_end_smoke():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import run_gate_experiment as rge

    sys.argv = ["run_gate_experiment.py", "--n-events", "600", "--seed", "99"]
    result = rge.main()
    assert 0 <= result["naive_wrong_preference_count"] <= 12
    assert 0 <= result["dr_wrong_preference_count"] <= 12
    assert 0 <= result["click_vs_7session_value_disagreements"] <= 12
    assert result["dr_mean_abs_pct_error"] >= 0
