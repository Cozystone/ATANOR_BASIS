# First motor attempts, public diagnostic, no Gate 1 evaluation

Test existing methods first. No action sampling, novelty score, random
initialization, count bonus, state labels or policy switch. Fixed motor
bias -0.001 per index breaks initial symmetry. First choice is not
evidence. Also compare exact ties with lowest-index argmax.
All learners receive chosen nutrient intake net of any action costs,
and the body has a constant metabolic expenditure b. Test raw sample
mean, optimistic mean (initial 1), sample mean of body change, cumulative
body change (aspiration satisficing), discounted cumulative change (.95),
and deterministic fatigue (raw mean less a usage trace with retention .9
and increment .10). The latter and optimism are explicit exploration
controls, not candidates. All action scores start at zero except optimism.

1. No stochasticity anywhere. Five available motors, first motor yields
.80 for 128 contacts, then either .25 or stays .80. Remaining yields are
every permutation of .10,.15,.20,.80. No change signal. 256 more contacts.
Expenditure .50, sensitivity 0,.20,.35,.65,.90. Require previously unused
motor attempted within 32 contacts after change, new viable motor used
>=95% over last 64, no switch in unchanged twin or prechange. Require all
24 permutations, and strict score wins at first switch. Report latency,
including permanent failures. Rules shared across all positions.
Include exposure to pure symmetry (no bias, deterministic ties).

2. Transfer to unchanged check/learn.py world. Public seeds 421-426,
all four conditions, no learner randomness. Also deterministic normal world
with periodic balanced outcomes and all permutations of motor labels.
Use same learner for both stages, update both by realized net energy
minus metabolism for body-based rules. Sweep the same b values, do not
pick a winner from the sweep. At b=.50 report previously untried check
(first preparation not inspect, then inspect later), final-quarter actual
behavior, and control failure cases. Last-quarter normal short inspection
>=80%, normal long waiting >=80%, <=15% inspect for each negative control
and long normal, >=85% terminal accuracy after normal short inspection.
Require >=5/6. A first try alone does not imply useful information seeking.
No new architecture if known methods suffice for the first-action question.
