# Online prediction, attempt 1

Based on b6de97d. No sealed or held-out lives. Single configuration for every family.
Target: mean mature features loss <17 and compare to published lag32+noise 16.08.
Screen public seeds 1..6 (500 laws), then public paired 11..16 (2000 laws).
Screen rule: at least 5/6 features lives <17. No hyperparameter sweep.
Report one-contact-position curves and every public family if qualified. No gate claim.
Attempt 2 allowed only if screen fails. Do not tune from paired 11..16 outcomes.

One online network with learned projections, noise-dependent divisive normalization
and a recurrent bank of Bayesian linear heads. Predict before label. Compare against
the same tracker without divisive normalization and a single-head variant. Neither the
latent rank, true variance, duration law nor switching times are inputs. Noise refers
to effective unexplained variance, which includes model error.
Change metric: after seeing the observation, posterior mass on runs aged at most
three observations. Report detection within first three observations, false alarm
fraction at positions >=3, and pooled confusion counts at probability 0.5.
This is a change detector diagnostic, not precision at labeling individual noise samples.

## Public results on the frozen configuration

Run with Python, NumPy and Numba from the repository root in this order.

    python -B gate1/astra/measure.py screen
    python -B gate1/astra/measure.py paired
    python -B gate1/astra/shock.py

Screen 6/6 below 17. Public seeds 11 through 16 each beat the published
lag-32 noise-adaptive cross prior (mean 16.08) on features.
Mean sum of squared errors over the first 32 observations of each of the last
400 laws, except stats which uses mean squared error over the entire stream.

| Family | Online | Fresh clone at every boundary |
|---|---:|---:|
| features | 13.6552 | 23.1965 |
| subspace | 4.1772 | 18.3102 |
| sparse | 5.2970 | 18.3479 |
| stats | 0.4077 | 0.4137 |
| none | 17.7897 | 17.7420 |

On features, the first and last tenths scored 17.588 and 13.707.
Removing divisive normalization gave 14.6475. Retaining one hypothesis gave
18.9804. Each ablation keeps the rest of the algorithm fixed.
1769/2400 changes triggered an alarm within three observations.
2404/233530 ticks outside those windows triggered alarms.

Post hoc shock diagnostic on features uses every 25th mature transition.
For each prefix, both branches see the same first new observation. Only the
impulse branch returns to the prior law for the next two observations with
identical inputs and observation noise. The evaluator reconstructs coefficients
to generate observations and checks the original losses and shared prefix output.
The model receives X and Y only. Alarm counts at each exact tick out of 96
were 39, 51, 47 for persistent changes and 39, 34, 17 for impulses.
This endpoint differs from detection at least once over three ticks.

This is a hybrid statistical readout. It stores dense covariance matrices
and uses spectral decomposition. There is no matched resource claim, independent
held-out confirmation, or claim of a novel synaptic rule.

## Feature learning extension, prospective screen

Frozen comparison to 13.6552. Use the same seeds and stream lengths. Learn
individual nonlinear directions from posterior-weighted errors inside the
estimated subspace. Mix an isolated contamination likelihood into continuing
heads. Use dynamic covariance allocation. Report resident state separately
from peak workspace. No resource parity claim. Test frozen directions and
no contamination as ablations. Screen 5/6 below 13.6552 on short lives or
one revision only. Report long public paired scores, shock endpoints and
other families. No tuning on long results, no hidden seeds or sealed files.

## Nonlinear extension results

Run plastic_measure.py screen, plastic_measure.py paired, plastic_shock.py and
audit.py in gate1/astra in sequence. The audit also requires SciPy.
All streams use one configuration. These are public exploratory scores.

| Family | Prior reader | Adaptive fields | Fresh clone |
|---|---:|---:|---:|
| features | 13.6552 | 6.3996 | 25.7367 |
| subspace | 4.1772 | 4.1160 | 20.7578 |
| sparse | 5.2970 | 5.3181 | 20.6215 |
| stats per tick | 0.4077 | 0.4790 | 0.5652 |
| none | 17.7897 | 18.5335 | 19.7684 |

Features first and last tenths 18.682 and 6.441. At position 16, MSE 0.02254.
Freezing W and gain gives 16.3931. Removing contamination gives 6.4205.
The large difference comes from learning the activation directions and gains.
The filtered residual uses posterior readout coefficients and pre-update errors.
This is a local approximation, not an exact gradient through inference.

2378/2400 transitions detected within three ticks. 804/233530 other ticks
flagged. In the 96 matched pairs, persistent alarms at ticks one to three
were 79,83,89 and impulse alarms 79,17,5. This synthetic contrast does not
guarantee robustness to arbitrary outliers.

Post hoc one-to-one matching of final columns against normalized world axes
uses absolute cosine and maximizes the total over permutations. Mean across
48 axes 0.99809 (minimum 0.99650), compared with 0.57588 for Q alone.
Reproduced all per-law losses and checked that changing the middle label
and truncating the future leaves predictions through that tick unchanged.
The learner uses tanh like the known generator. Generalization beyond this
family is open. No claim of independent confirmation or novelty.

For n=32 and final rank 8, resident learning arrays Q,C,trace,W,gain,m,P,
age,weights occupy 1926 numeric entries versus 9518 for the previous reader
(with D instead of W,gain). Excludes scalars, scratch, logs and evaluator.
Initial full rank still costs 10542 entries. Dense C and eigensolve remain.

## Adaptive nonlinearity, first screen

All six public stats lives ended at full rank 32 with higher loss than the
earlier reader. Test shrinking the initial nonlinearity and direction learning
by spectral compression c = 1 - (rank / n)^4. At c = 0 use the continuous
linear limit of the same units. This inductive bias may harm nonlinear
full-rank worlds. No family input. Public screen seeds 1-6, 500 laws each.
Require paired improvements in stats on at least five seeds and features
mean within 3% of the plastic reader. If successful run unchanged on public
11-16, 2000 laws, all five families, shock and alignment audit. No held-out
access. Report all regressions. Results are exploratory.

### Compression results

Append --compress to each of the four commands above. Results live under
results/compressed. Without the flag the prior algorithm stays selected.
Screen mean stats 0.99693 to 0.90638 (6/6 improved), features 8.08142 to
8.08268. No settings changed after the screen.

| Public family | Previous | Compressed | Lower loss |
|---|---:|---:|---:|
| features | 6.39955 | 6.39858 | 6/6 |
| stats per tick | 0.47905 | 0.40135 | 6/6 |
| subspace | 4.11604 | 4.11605 | 3/6 |
| sparse | 5.31808 | 5.31805 | 4/6 |
| none | 18.53347 | 17.65064 | 6/6 |

The material changes are stats and none. On features, 2379/2400 transitions
detected and 802/233530 false alarm ticks. Third observation alarms 89/96
persistent vs 5/96 transient. Axis matching mean 0.99810. Prefix checks
and all per-law loss comparisons against the archived compressed run passed.
No extra trained parameters. Full rank disables nonlinear field learning
until dimension reduction occurs. This world-dependent limitation remains.

## Local screen 1

Replace the full input moment and eigensolve with 12 competing units.
Accumulate products of presynaptic input and a postsynaptic delayed trace.
Periodically apply lateral inhibition and per-neuron normalization. Infer
compression from the units' running predictive correlations. Within the
bottleneck store one symmetric synapse per pair for posterior updates.
Outside it use diagonal uncertainties. Allow broadcast errors, shared
normalization and hypothesis competition, no n by n weights, decompositions,
inverse or replay. Width is fixed, not an oracle rank.
Screen public 1-6 on 500 laws, at least 5/6 feature losses within +10% of
the matched compressed scores or better. At most one revision. On success
compare 11-16 over all 5 public families. Report maintenance separately on
each family (mean no worse than +5%), persistent arrays, dominant MAC counts
and paired wall times. No official or held-out evaluation.

Screen 1 failed 0/6 on features. Two runs retained rank 9 at maturity.
Last revision keeps existing receptive fields across rank changes and learns
them in input coordinates. Attenuate gradients outside the current subspace
rather than deleting them. Discount stale competition scores. Same criteria.

### Local trials closed after two screens

Reproduce local1 at 0366702 and local2 at 5f0ab42 via
python -B gate1/astra/local_measure.py screen local1 (or local2).
Use resources.py on the latest branch to read both archives.
The 500-law comparison uses the same public streams for both readers.
Features 8.083 reference, 10.342 first (0/6), 10.060 second (3/6).
No long run or holdout opened. Do not compare to the 2000-law score.
Second screen stats per tick 0.9064 reference vs 0.8688 local.
Last-fifth mean active dimensions in failed lives 3,4,6 were 7.00,
8.37,7.30 vs 8.00 for all three successful lives. Rank changes
discard readout state. This association does not isolate causality.

Second screen summed prediction/update wall seconds in four workers
were 1.005 vs 1.240 for features and 1.241 vs 0.482 for stats.
Timings include allocation and wrapper costs, exclude world generation.
Persistent array bytes at rank 8 were 15408 vs 15312, at 32 were
84336 vs 16432. Local maximum 17160 at rank 11. These are array
counts, not process peaks. Dominant per-tick MAC estimates at rank 8
were 3392 vs 3260 and at 32 were 18432 vs 1984. See resources.py
for exclusions. Pair inhibition implements sequential Gram-Schmidt.
A shared maximum, rank controller and posterior normalization remain.
This is bounded-width synaptic learning with shared signals, not an
autonomous rule per synapse. The default compressed reader is unchanged.
