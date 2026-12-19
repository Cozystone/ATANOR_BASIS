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
