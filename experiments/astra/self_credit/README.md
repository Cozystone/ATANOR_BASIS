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
