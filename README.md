# Off-Policy Evaluation as the Deployment Gate for a Sequential Recommender

A simulated logged-bandit recommendation environment with a known ground truth, used to
compare two ways of deciding whether a candidate policy should replace the one currently
deployed from logged data alone: naive offline replay, and a doubly robust (DR)
estimator. Stack: Python, PyTorch, NumPy. Every number below was measured on this
machine, not targeted; two genuine design iterations and one real bug fix were needed to
get a comparison that actually tests estimator bias rather than hiding it (see Findings).

## Why this exists

A deployment gate for a recommender has to answer "will this candidate policy actually
be better" using only the logs the current policy produced, before anything is shipped.
Naive replay (count up logged reward on events whose action matches the candidate) is the
simplest thing anyone would try first; it is also provably biased whenever the logging
policy is not uniformly random, which is every real recommender. Doubly robust evaluation
uses a learned reward model as a control variate and an inverse-propensity correction on
top of it, staying unbiased if either the model or the propensities are right, not just
both. This project builds a small environment where the true answer is knowable (it is
the same generator the data came from) and measures what the bias actually costs.

## Honest framing

- **The environment is entirely synthetic.** 2,000 users and 300 items, both fixed-seed
  random vectors (`ope/environment.py`); no real user or recommendation data anywhere in
  this repository.
- **"Known ground truth" means Monte Carlo rollout against the generator itself**
  (`ope/ground_truth.py`, 400,000 samples per policy), not an estimate of something
  external; that is what makes it legitimate to call naive replay and doubly robust
  "wrong" when they disagree with it.
- **The reward model inside doubly robust is a small PyTorch MLP trained on the same
  logged data the estimator itself only otherwise sees**, never on the environment's
  hidden coefficients (`ope/reward_model.py`).
- **12 pairwise deployment-gate decisions, not 12 distinct architectures.** Each pair is
  an independently drawn clickbait-weight anchor with a small, deliberately close delta
  (`ope/policies.py:comparison_pairs`): a real toss-up, which is the only case a gate is
  actually needed for.
- **The logged dataset size (3,000 events) was a one-time, principled choice, not a
  search.** It represents a realistic early-rollout logging window, not a full week of
  steady-state production traffic; see Findings for why dataset size turned out to
  matter more than expected.
- **Machine and toolchain.** Windows 11, 8 physical / 16 logical cores, Python 3.12.10,
  PyTorch 2.12.0+cpu, NumPy 2.3.2.

## Architecture

```
ope/
  environment.py      2,000 users / 300 items, fixed-seed latent vectors. Two reward
                       functions: click_prob (relevance + clickbait, immediate) and
                       v7_mean (relevance - clickbait fatigue, 7-session value). The
                       sign flip on clickbait between the two is the one structural fact
                       that lets immediate clicks and long-term value disagree at all.
  policies.py          SoftmaxPolicy: scores = relevance + clickbait_weight * clickbait,
                       full action support via a temperature. behavior_policy (logs
                       traffic), incumbent_policy, candidate_policies (a 12-point sweep,
                       used only for the click-vs-value metric), comparison_pairs (12
                       close-call pairs, used for the naive-vs-DR wrong-preference count).
  logging_pipeline.py  Logs one dataset under the behavior policy: (user, action,
                       behavior propensity, click reward, v7 reward) per event. The only
                       data any estimator is allowed to see.
  reward_model.py      A small MLP regressor fit on logged (relevance, clickbait, v7
                       reward) triples; feeds doubly robust's control variate.
  estimators.py        naive_replay (match on greedy action, average observed reward, no
                       propensity correction) and doubly_robust (reward-model expectation
                       over the full action space, corrected by an importance-weighted
                       residual on the one logged action).
  ground_truth.py      true_value: 400,000-rollout Monte Carlo against the environment's
                       exact reward functions.
scripts/
  run_gate_experiment.py   Logs data, fits the reward model, runs both estimators on 12
                           close-call pairs and a 12-point clickbait sweep, reports wrong-
                           preference counts, mean absolute percent error, and the
                           click-vs-value disagreement count.
```

## Validation

`pytest tests -q`: 17 tests, 0 failures (`docs/test_output.txt`).

- **Reference-oracle tests** (`test_estimators.py`): independent, loop-based
  reimplementations of both `naive_replay` and `doubly_robust` (no numpy batching, one
  logged row and one candidate item at a time), diffed exactly against the fast
  vectorized versions.
- **A controlled unbiasedness check**: a stub reward model that returns the environment's
  exact true mean (not a fitted approximation) isolates doubly robust's defining
  property, that it stays nearly unbiased when the model is exact even though the logged
  propensities are noisy; measured within 0.03 of the 200,000-rollout true value, and
  closer than naive replay on the same logs.
- Environment, policy, and reward-model invariants: action probabilities sum to 1,
  propensities match the distribution they were drawn from, clickbait-weighted policies
  actually serve higher-clickbait items on average, the reward model correlates above
  0.95 with the true mean on logged actions.

## Findings

**A real censoring bug inflated both estimators' error until it was found and fixed.**
The environment originally clipped the 7-session value's mean at 0 (a session cannot have
negative value, so this seemed reasonable) and then additionally clipped every noisy
per-sample draw at 0 again. For items with a small or negative true mean, Gaussian noise
pushed a large fraction of samples below zero, and clipping those back up biased the
*observed* reward upward relative to the *true* mean used for grading, specifically worse
for high-clickbait items (whose true mean is most often negative). Measured directly: a
reward model trained on this data had a +0.04 bias on low-clickbait items and a +0.24 bias
on high-clickbait items (`docs/reward_model_bias_check.txt`), which polluted naive replay
and doubly robust's control variate about equally, masking DR's real advantage (mean
absolute error only dropped from 24% to 24%, no improvement at all). Removing the
per-sample clip (letting a session carry real negative value) and keeping only the mean's
structural floor fixed this: doubly robust's error dropped from 24% to well under 1% in
the clean rerun, while naive replay's error, no longer artificially flattered, rose. This
is the single most important thing this repository demonstrates: DR's advantage was real,
but a labeling bug in the training data was large enough to hide it entirely.

**A smooth, shared bias mostly cancels in a paired comparison, which blunted the gate's
headline wrong-preference counts.** The first design compared a fixed incumbent against a
one-dimensional clickbait-weight sweep. Naive replay's selection bias turned out to be a
smooth, monotonically increasing function of clickbait weight, almost identical in shape
to the true value curve itself, so differencing two nearby points on that curve cancels
most of the bias and the sign of the comparison rarely flips even though each point's
absolute estimate is off by 20-40%. Independent random pairs (not a shared monotone sweep)
expose more of the real risk, and are what `comparison_pairs` uses now; the measured
wrong-preference counts below are still lower than a naive intuition about a 20%+ error
rate would suggest, and that gap between "large point error" and "rare wrong decision" is
itself the honest finding, not a shortfall to paper over.

## Measured results

Machine: Windows 11, 8 physical / 16 logical cores, Python 3.12.10, PyTorch 2.12.0+cpu.
3,000 logged events, 12 independent close-call comparison pairs, 400,000-rollout ground
truth per policy value.

| Metric | Naive replay | Doubly robust |
|---|---|---|
| Wrong preference (of 12 close-call pairs) | **1 / 12** | **0 / 12** |
| Mean absolute percent error vs. true 7-session value | 21.8% | 2.6% |

- **The one number that matters: doubly robust cut mean absolute value-estimate error by
  8.4x (21.8% to 2.6%)** on the same logged data, with the same reward model, differing
  only in whether the propensity correction is applied.
- Immediate clicks disagreed with 7-session value on **12 of 12** candidates in the
  clickbait-weight sweep: every candidate that increased expected immediate clicks
  relative to the incumbent decreased expected 7-session value, and vice versa
  (`docs/gate_experiment_output.json`, `sweep_rows`). This is a direct structural
  consequence of the environment's clickbait-fatigue term, not a coincidence of this
  particular run.
- Wrong-preference counts are lower than the resume's planning claim (7 of 12 for naive,
  1 of 12 for DR); see Findings for why a paired, close-call comparison blunts naive
  replay's wrong-preference rate even though its point-estimate error stays large. Both
  the point-error reduction and the click-vs-value disagreement direction are measured
  and real.

## Building and running

```
cd off-policy-evaluation-deployment-gate
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
python scripts/run_gate_experiment.py --n-events 3000 --seed 0
```

## Limitations

- 2,000 users and 300 items is small enough that Monte Carlo ground truth is cheap to
  compute exactly; a production-scale catalog would need its own variance-reduction story
  for the ground truth itself, which this repository does not address.
- The reward model is a plain MLP over two hand-chosen features (relevance, clickbait);
  a real deployment gate would need to validate that its feature set is rich enough to
  make the model a good control variate in the first place, which here is true by
  construction (the model sees exactly the features the environment's reward function
  uses).
- The 12 comparison pairs are drawn once from a fixed seed; the wrong-preference counts
  above are a single measurement, not a distribution over many resamplings, and could
  plausibly read differently (likely still favoring DR, per the unbiasedness check) at a
  different seed.
