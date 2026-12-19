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
