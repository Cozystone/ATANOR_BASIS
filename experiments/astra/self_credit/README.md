# Pre-registration: diagnostic only

Six independent features lives, seeds 85001..85006, 2000 laws each. No sweep, retry or task-boundary input.
Compare identical sampled revisions at their immediate next triple and after one intervening epoch.
Primary endpoint: absolute bias of mean one-contact gain vs evaluator-only fresh-law conditional Monte Carlo.
Secondary: paired change (after minus before), sign agreement by tag, delayed adjacency-only control.
Report per life and number improved, no first-gate claim. No parameter fitting from scores in this audit.

The moving probe is a normalized 0.9 trace of y*x with tanh(sqrt(n) dot) feature. Baseline
one-contact kernel x·z; extra kernel 0.25 q(x)q(z). Sample one update uniformly from
each epoch of 3j ticks. Immediate next triple is audited, never used for selecting the update.
In epoch j+2 score the frozen versions on j+2 triples. Keep only completed epochs.
Primary summaries weight tags by birth epoch length. Report all and separately the subset
for which the intervening epoch covers the world generator's maximum law duration (evaluator only).
Fresh-law reference integrates Gaussian coefficients and noise, with 8192 independent input pairs per
life shared across revisions. Screen diagnostic, not a second set of training lives or a growth trial.

## Second and last diagnostic, separate seeds 86001..86006

Identical probe and auditor. Each delayed epoch is trimmed to complete groups of 24 samples.
Compare triplet, adjacent-only and an 8-sample all-pairs cut-balanced cross term with mean
adjacent penalty. Primary: sign agreement for the paired revision vs delayed adjacent.
Secondary: mean absolute tag errors and balanced sign accuracy. No selection/tuning.

## Interpretation and reproduction

Use Python, NumPy and Numba. Run python -B audit.py then python -B matched.py and
python -B balanced.py in this directory. The archived public generator is imported from
../local_cross_1219. The scripts regenerate the JSON outputs. No sealed data.
The learner trace moves every tick. We sample revisions independently of observations,
then audit immutable before/after copies. Scoring is off the learning path. It does not
update a growth policy. Logs and vectorized evaluator state are not a memory benchmark.
The score is extra one-shot gain relative to predicting from the dot product.
The independent reference integrates theta and observation noise but estimates the input
expectation with 8192 pairs. Near-zero signs are uncertain. The six lives are independent,
not the many edits within each life. Scores are weighted by birth epoch length per life.
The done-epoch sample is length-censored. The exact argument below applies at fixed
deterministic times independent of law content, not to all possible adaptive selections.

First run: version mean reference -0.005449, immediate +0.027828, delayed -0.005621.
Per-life absolute deviations averaged 0.033277, 0.000957 for immediate and delayed.
Post hoc equal-count first delayed triple: 0.022919. Revision sign accuracy was
49.80%, 55.78%, and 51.11% respectively. Delayed adjacent-only: 59.13%.
Always-negative version accuracy 94.50%, so raw version accuracy is misleading.
Second run: balanced 57.6849% vs adjacent 57.6930% revision sign agreement,
4 of 6 wins. Revision MAE 0.003658 vs 0.004025. Primary endpoint not met.
No first-gate loss or counterfactual performance of a closed learning loop is claimed.

balanced.json rows: epoch, oracle before/after, triple before/after, adjacent before/after,
balanced before/after. Metrics: revision then version, triple/adjacent/balanced,
sign accuracy, balanced accuracy, MAE, signed deviation. See summary.txt and matched.txt.
