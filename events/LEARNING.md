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

## Verdict: learnable distributions, no pulse advantage

Run python -B events/delayed.py then python -B events/adaptive.py with
NumPy, SciPy and Numba. Raw outputs delayed.json and adaptive.json.
442368 expectations, scored on the last half conditional on silence.
Six-seed mean Brier scores, lower is better.

| world, age | TD(1) | change | pulse | adaptive pulse | adaptive calendar | oracle |
|---|---:|---:|---:|---:|---:|---:|
| steady 16 | .1726 | .1729 | .1725 | .1726 | .1726 | .1722 |
| steady 64 | .1065 | .1066 | .1063 | .1063 | .1064 | .1059 |
| changes 16 | .2256 | .2227 | .2096 | .1942 | .1915 | .1704 |
| changes 64 | .1346 | .1352 | .1294 | .1229 | .1214 | .1043 |
| tail 16 | .2599 | .2593 | .1989 | .1990 | .1975 | .1959 |
| tail 64 | .2692 | .2688 | .1903 | .1903 | .1887 | .1867 |

A scheduled alarm posts one discounted negative count. A matched late
receipt retracts it at the correct age and adds positive mass. Delay
histogram bins update only on receipt. The adaptive comparison mixes joint
masses from two independent estimates with a common random draw. Calendar
uses discounted receipts per unit exposure, exploiting one start per tick.
Raw no-alarm counts instead discount from the origin. Calendar forecasts
do not need alarms even though the evaluator computes all methods together.

At 64 in changing laws the adaptive pulse labels 96.84% of late arrivals
as omissions at 0.5. At a retrospective per-seed false-positive cap of
10% it detects 28.27% of true omissions. This diagnostic rejects ties as
a block and penalizes discrete scores, so do not rank against the oracle
by recall10. AUC pools channels within each seed. Within one fixed law
and channel, survivors of identical age have indistinguishable outcomes
in distribution given the observable history. No per-instance certainty.

The detector uses per-channel state, receipt IDs, a queue and an expanding
histogram. The empirical observation window underrepresents very long
delays. TD and change filtering suffer from 256-tick censoring in the
tail world. Their results apply only to these controls. No claim of
novelty, fixed memory, event speedup or passing the independent gate.
Stop after this revision.
