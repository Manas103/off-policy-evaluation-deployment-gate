"""The deployment-gate experiment: log one dataset under the behavior policy, then ask
for each of 12 candidate policies whether it should replace the incumbent, by naive
replay and by doubly robust, and check both answers against known Monte Carlo ground
truth. Also measures how often the immediate-click ranking disagrees with the 7-session-
value ranking across the same 13 policies (12 candidates + incumbent).

Usage: python scripts/run_gate_experiment.py [--n-events N] [--seed S]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from ope.environment import Environment
from ope.estimators import doubly_robust, naive_replay
from ope.ground_truth import true_value
from ope.logging_pipeline import collect_logs
from ope.policies import behavior_policy, candidate_policies, comparison_pairs, incumbent_policy
from ope.reward_model import fit_reward_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-events", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = Environment(seed=args.seed)
    behavior = behavior_policy()
    incumbent = incumbent_policy()
    candidates = candidate_policies(n=12)

    logs = collect_logs(env, behavior, n_events=args.n_events, seed=args.seed + 1)
    model = fit_reward_model(env, logs.user_idx, logs.action, logs.v7_reward, seed=args.seed + 2)

    incumbent_true = true_value(env, incumbent, seed=args.seed + 100)

    # Part A: 12 independent pairwise deployment-gate decisions, A vs B.
    pairs = comparison_pairs(n_pairs=12, seed=args.seed + 500)
    pair_rows = []
    naive_wrong = 0
    dr_wrong = 0
    naive_abs_err_pct = []
    dr_abs_err_pct = []
    for i, (a, b) in enumerate(pairs):
        true_a = true_value(env, a, seed=args.seed + 600 + 2 * i)
        true_b = true_value(env, b, seed=args.seed + 601 + 2 * i)
        true_a_wins = true_a["v7"] > true_b["v7"]

        naive_a, naive_b = naive_replay(env, a, logs), naive_replay(env, b, logs)
        dr_a, dr_b = doubly_robust(env, a, logs, model), doubly_robust(env, b, logs, model)

        naive_a_wins = naive_a > naive_b
        dr_a_wins = dr_a > dr_b
        if naive_a_wins != true_a_wins:
            naive_wrong += 1
        if dr_a_wins != true_a_wins:
            dr_wrong += 1

        for name, true_v, est in (("a", true_a["v7"], naive_a), ("b", true_b["v7"], naive_b)):
            if not np.isnan(est):
                naive_abs_err_pct.append(100.0 * abs(est - true_v) / true_v)
        for name, true_v, est in (("a", true_a["v7"], dr_a), ("b", true_b["v7"], dr_b)):
            dr_abs_err_pct.append(100.0 * abs(est - true_v) / true_v)

        pair_rows.append({
            "pair": i, "a": a.name, "b": b.name,
            "true_a_v7": true_a["v7"], "true_b_v7": true_b["v7"], "true_a_wins": true_a_wins,
            "naive_a_v7": naive_a, "naive_b_v7": naive_b, "naive_a_wins": naive_a_wins,
            "dr_a_v7": dr_a, "dr_b_v7": dr_b, "dr_a_wins": dr_a_wins,
        })

    # Part B: the 12-point clickbait-weight sweep vs the incumbent, for the click-vs-
    # value disagreement metric only (a smooth sweep is the right tool for showing a
    # consistent directional disagreement, not for stress-testing estimator bias).
    sweep_rows = []
    click_value_disagreements = 0
    for i, cand in enumerate(candidates):
        true_c = true_value(env, cand, seed=args.seed + 200 + i)
        value_better = true_c["v7"] > incumbent_true["v7"]
        click_better = true_c["click"] > incumbent_true["click"]
        if click_better != value_better:
            click_value_disagreements += 1
        sweep_rows.append({
            "candidate": cand.name, "true_v7": true_c["v7"], "true_click": true_c["click"],
            "value_better_than_incumbent": value_better, "click_better_than_incumbent": click_better,
        })

    result = {
        "n_events": args.n_events,
        "incumbent_true_v7": incumbent_true["v7"],
        "incumbent_true_click": incumbent_true["click"],
        "naive_wrong_preference_count": naive_wrong,
        "naive_wrong_preference_of": len(pairs),
        "dr_wrong_preference_count": dr_wrong,
        "dr_wrong_preference_of": len(pairs),
        "naive_mean_abs_pct_error": float(np.mean(naive_abs_err_pct)) if naive_abs_err_pct else float("nan"),
        "dr_mean_abs_pct_error": float(np.mean(dr_abs_err_pct)),
        "click_vs_7session_value_disagreements": click_value_disagreements,
        "click_vs_7session_value_disagreements_of": len(candidates),
        "pair_rows": pair_rows,
        "sweep_rows": sweep_rows,
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
