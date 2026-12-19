# Learning arrival probability and time, development protocol

CPU, six public seeds 201..206, six independent cue channels with a new
expectation each tick per channel, 4096 ticks. No final gate seeds.
Only the start and a timestamped matched receipt are visible. No negative
labels, duration limit, change flags or distribution parameters for the
candidate. Multiple outstanding requests may overlap. The world owns matching.
Compare stationary, unannounced changes and long-tail delays. Independent
Bernoulli incidence per channel, two-component geometric delays. At changes
redraw both incidence and timing. Score forecasts frozen at issue, before any
outcome for that request. No feedback of scores to learners.

Primary: among requests still silent at 16 and 64 ticks, estimate the chance
of permanent omission. Evaluate each age separately over the last half.
Report AUC, Brier score, recall and late arrivals mislabeled at threshold
0.5, plus oracle conditional probability using the true origin law. Also
measure incidence MAE, conditional CDF MAE, early vs late, and actual premature
timer rate. A pulse is provisional and is not a hard classification. Compare
fixed timeout, pooled observations, per-cue exponentially discounted count
and delay histogram, finite-horizon tabular TD(1) and Bayesian run-length
filter on matured outcomes. The latter two use 256-tick censoring, not oracle
labels. Include an ablation of alarm-based updates and a diagnostic of
calendar-age exposure correction. No data-dependent retuning. Claim a
predictive advantage only for lower mean Brier than every nonoracle method
at both ages in all worlds and paired wins in at least five of six seeds.
This is an independent engineering check, not Claude's evaluation.

Two indistinguishable processes can put identical mass before the last
observation and split the remainder arbitrarily between late and never.
An eventual probability therefore depends on assumptions about the tail.

## First read and last revision

The pulse trails calendar counts in five of six Brier means. On changing
laws the 64-tick late false-positive fraction is 0.985. Compare one
revision only on the same disclosed development worlds. Keep the initial
criterion. No independent confirmation. Estimate short and long time
histograms. When recent short-latency receipt frequencies disagree with
the long estimate beyond sampling uncertainty, put more weight on the
fast clock. Include a two-timescale calendar comparator. Report regressions
and discrimination at a fixed false positive budget as a diagnostic.
