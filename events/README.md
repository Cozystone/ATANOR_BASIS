# CPU event clock, registered before execution

Scope is scheduling only. No model training, GRU comparison or claim of
solving delayed credit. One CPU thread, float64, 256 cells, 32 blocks of
8, decay 0.997 per tick. A signed impulse adds a fixed synaptic vector,
clipped to [-1,1]. Dense reference decays every cell and applies only
the supplied sparse impulses. Lazy variant uses block timestamps and a
shared precomputed decay table for short gaps, analytic power otherwise.
Both consume identical ordered sparse input, return the entire final
state, and include all per-stream state initialization. No dense readout
each tick. Separately report the cost of forming events from dense flags.
Measure full snapshots every tick as a diagnostic where laziness loses.
Baseline and lazy code use the same compiler and precision.

Independent Bernoulli activation per block with p=0.01,0.10,1.00. Six
streams per density, 32768 ticks each, seeds 101-106. Warm up before
timing. Median of 7 interleaved repetitions per stream, then median of
six paired speed ratios. Report all, including regressions. Check max
absolute state discrepancy <=1e-5 at final and at intermediate prefixes.
Thresholds on sparse input: >=5x at 1%, >=2x at 10%, time <=1.20 of
reference at 100%. All required. No retuning after seeing results.
Trace generation, precomputed constants and JIT excluded. Any measured
benefit applies only to this block workload and output contract.

## Results on Ryzen 9 9950X3D

Run python -B events/cpu.py. Raw milliseconds in cpu.json. Ratios below
are medians of paired ratios, not ratios of medians.

| Input probability | Sparse speedup | With encoding on both sides | Full read each tick |
|---|---:|---:|---:|
| 1% | 9.85 | 1.71 | 1.03 |
| 10% | 1.79 | 1.23 | 1.03 |
| 100% | 0.92 | 0.95 | 0.91 |

Maximum absolute error 1.89e-15. The 10% target failed on all six
streams. Do not adopt as a universal replacement. Encoding ratios use
sums of separately measured medians. The dense reference consumes
events too. A native dense input kernel could skip encoding entirely.
This tests propagation only, excluding internal timer scheduling.

## One internal alarm, reversible prediction error

Run python -B events/absence.py. A predictive synapse estimates a probability
p of eventual arrival. F(t) is the delay CDF conditional on arrival. Freeze
these forecasts for this expectation. Time here is elapsed time.
Given silence, posterior eventual arrival probability is
r(t) = p(1-F(t))/(1-pF(t)). The derivative of log(1-pF(t)) with respect
to the predicted logit is r(t)-p when F is fixed.

Draw independent uniform U once. Schedule a clock callback at the conditional
quantile F^-1(U/(1-p+pU)). Cancel it on actual arrival. The callback emits
-p at most once. With no arrival by t and exogenous observations, expected
cumulative pulse is -p H(t), where H(t)=(1-p)F(t)/(1-pF(t)), exactly r(t)-p.
Variance is p^2 H(t)(1-H(t)). A matched arrival emits 1-p if early, +1
if late. Both paths sum to 1-p. Multiply by the same frozen local eligibility
and learning rate for a synaptic update. Other additive increments commute.
The identity does not undo actions, clipping, changed tags or optimizer state.

Within one-pulse estimators required to reach exactly -p on every permanent
omission, the amplitude must be -p and the CDF must be H for unbiasedness
at every deterministic time. This narrow uniqueness does not imply novelty.
It is stochastic rounding of a survival score coupled across time.
A uniform midpoint grid of 4096 over 28 cases gave max error 0.000117191.
That is quadrature error, not single-timer accuracy. For continuous F,
the probability of a premature pulse conditional on eventual arrival is
(1-p)(-log(1-p)-p)/p^2, about 17.3% at p=.9. Never use a pulse as a verdict.

The caller supplies p, quantiles and event matching. Missing and very late
arrivals are unidentifiable without assumptions. Preserving arbitrary late
corrections needs retained tags or a finite validity contract. Many live
forecasts can exhaust memory. Clock scheduling, probability learning and
endogenous feedback require independent evaluation. No sealed or new world
tests. Compare with microstimulus TD, change filtering and direct survival
scoring before claiming benefits.

Prior art and limits:
- https://pubmed.ncbi.nlm.nih.gov/40532027/ auditory omission responses in rats.
- https://wrap.warwick.ac.uk/id/eprint/58755/1/WRAP_Ludvig_neco%252E2008%252E11-07-654.pdf microstimulus TD.
- https://proceedings.mlr.press/v139/liu21g.html integrated intensity for omissions.
- https://doc.akka.io/libraries/akka-core/current/typed/failure-detector.html tail-based suspicion.
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13678029/ mixture cure prediction.
- https://cdn.aaai.org/ojs/16587/16587-13-20081-1-2-20210518.pdf delayed positives in feedback streams.
