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
