# Instrumental checking: first public development protocol

Independent of Gate 1, not a sealed test. No reuse of the closed pulse
hypothesis. Six public seeds 401-406, 8192 consecutive opportunities per
life. Each life interleaves two observable physical deadlines, 8 and 32,
at random. Every initial observation is silence. Hidden state is delayed
arrival vs permanent absence. State is independent of deadline. A delayed
arrival occurs at 24 with probability .96 and at 64 otherwise. The body
must commit before the deadline. Three randomly permuted preparation
actions (direct, wait, inspect) consume 0, .04, .12 energy; expose constant
silence, arrival by deadline, or a noisy binary sensor respectively.
Two randomly permuted terminal actions yield one unit of energy or zero
depending on hidden state. Neither hidden state nor any correctness label
is sent to the learner. Sensor sign is randomized. Independent life
conditions: balanced prior and .91 sensor accuracy, balanced and .50,
skew prior .97 and .91, and balanced .91 with meal energy .20.
No condition IDs. Final environment energy is meal minus expenditure.
Known scalar objective: maximize net body energy. No exploration payoff.

Before training: best attainable expected net energy is max over actions
of sum over sensory outcomes of max over motor actions of the joint
probability of that outcome and a meal, times meal size, minus expenditure.
Balanced reliable: short .79 inspect, long .94 wait. Useless sensor:
short .50 direct, long .94 wait. Skew: .97 direct both. Small meal:
short .10 direct, long .156 wait. Oracle accounts for unseen uncertainty.

Learning: same online softmax motor variability (temperature .25 in energy
units for both choices), then read the greedy policy without further updates.
No forced trial order. Also report last quarter actual stochastic behavior
and a zero-temperature-from-birth ablation. Tie breaks random. All models
learn by acting in their own copy of the same stream. No replay. Compare
cross-fitted action advantage, standard plug-in lookahead, empirical
model-free two-step returns, and fixed strategies. Use exact expected scores
of frozen policies, integrating hidden outcomes. No sampled test noise.

Require each seed to inspect when necessary and wait when enough, avoid
inspection with uninformative sensor, skew prior and cheap meal, choose
optimal terminal reactions on supported observations for selected actions,
and average regret <=.02. Screen 5/6. A superiority claim additionally
requires lower regret than plug-in on >=5/6 and mean margin >=.01.
No production or invention claim. No tuning on these outcomes.

## Result and last live-policy check

Frozen policies attain the ceiling 6/6 for cross and plug-in. Returns
misses the small-meal long deadline, zero with all conditions optimal.
Always-direct, always-wait and always-inspect with oracle final motors
average .5175, .6095 and .5205. No superiority. During live learning
cross inspects .6085 vs .3174 on the normal short vs long deadline.

One independent prospective live check. Identical worlds, new public
development seeds 411-416, same duration. Replace constant motor
temperature with Gaussian randomized value estimates at each decision.
Variance 1/(1+local visits), unit prior scale. No training/evaluation
switch, no extra reward or observation bonus. This is a count-based
exploration assumption, not a learned curiosity drive. Compare cross,
plug-in and returns with same sampler. Last quarter actual behavior per
seed: >=80% inspect normal short, >=80% wait normal long, <=15% inspect
in every negative control and normal long, >=85% correct terminal motor
after inspecting normal short, overall mean net energy within .02 of
oracle. Require 5/6. Retain .01 paired improvement and 5/6 wins against
plug-in for superiority. No further changes if missed.

## Live verdict: behavior observed, proposed advantage rejected

Run python -B check/learn.py and python -B check/live.py with NumPy.
Results are in results.json and live.json. Each method sees only its chosen
outcomes. The evaluator maps shuffled actions to readable names.
Mean of six per-seed last-quarter rates in percent, live seeds 411-416.

| method | inspect short | inspect long | wait long | blind short | small short | accurate after short check | energy | passes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cross | 99.10 | 2.98 | 96.71 | 1.49 | 14.93 | 90.48 | .66054 | 3/6 |
| plugin | 99.02 | 2.51 | 97.22 | 6.36 | 15.11 | 90.49 | .65943 | 2/6 |
| returns | 98.98 | 1.16 | 98.65 | 4.00 | 7.15 | 90.47 | .66194 | 6/6 |

Only cross failures: seeds 411,413,415 inspected at 18.11%,15.04%,16.98%
on short small-meal trials. The expected advantage of inspecting there
is .20*(.91-.50)-.12 = -.038. The randomized estimator can cross this
small gap. No isolated causal attribution to noise versus estimation bias.
The model-free baseline is sufficient here. Stop after the two checks.

For each preparation action and observed deadline, let d(s) be the learned
difference in energy from the two terminal motors following sensation s.
The benefit of allowing a different motor per sensation over the best
constant motor is (E|d|-|E d|)/2. Costs are subtracted once. Fold A selects
the sign for each observation and the constant sign. Fold B estimates their
difference in realized expected energy, then the roles reverse. This is
a cross-fitted estimate of standard instrumental information value. Its
constant-action reference is shared in expectation only because preparation
does not alter the food law. Plug-in directly estimates E max energy minus
cost. Returns averages actual net energy by first action and deadline.
The sampler uses engineered stochastic exploration, no information reward.
With greedy choices from birth, cross never inspected on normal trials.
Only deadlines alternate in one life. Sensor reliability, skew and meal
size vary between lives. This does not establish introspection, arbitrary
time generalization, or learning the body objective. No pulse code is used.

Related work: active measuring https://arxiv.org/abs/2005.12697 and
https://arxiv.org/abs/2303.08271, instrumental exploration in macaques
https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3001985
and homeostatic RL https://www.henniglab.org/assets/pdf/canon/Keramati2014.pdf .
