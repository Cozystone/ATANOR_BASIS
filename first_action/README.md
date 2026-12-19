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

## Results and scope

Run python -B first_action/test_motors.py (NumPy and Numba). The raw JSON
contains both tie conventions and all bills. For initial motor 0, the
discounted trace after j bad outcomes is
.95^j * .30 (1-.95^128)/.05 - .25 (1-.95^j)/.05.
It falls from +.09229 to -.16232 at j=16. The other motors retain neutral
trace. Their relative priority is determined by a fixed physical offset
or the tie rule. The decision to leave the current motor does not require
a tie, but selection among equally unknown alternatives requires asymmetry.
All 24 arrangements share the same first decline and are not independent
replications. A trace records preference, not a simulated energy reserve.

| Method at b=.5 | first postchange alternative | prechange alternatives | joint successes |
|---|---:|---:|---:|
| mean | never | 0 | 0/24 |
| optimistic | 2 | 4 | 0/24 |
| body mean | 156 | 0 | 0/24 |
| cumulative | 155 | 0 | 0/24 |
| discounted | 17 | 0 | 24/24 |
| fatigue | 3 | 30 | 0/24 |

Without offsets the discounted trace still leaves at 17 and settles in
all 24 runs but fails the strict unique-winner requirement in all of them.
At b=0,.20 it never leaves, .35 gives 35, .65 gives 8. At .90 even the
original food cannot sustain the agent and it switches before the change.
Subtracting a metabolic requirement is an aspiration assumption. It makes
untried neutral scores effectively optimistic relative to deficit actions.
The policy is a discounted relative of risk-sensitive satisficing,
not a discovery of information value or a new synapse.

Transfer at b=.50: 4 of 6 normal lives start with inspection. Only 2/6
are eligible to demonstrate a later first inspection and both do at t=2
(zero-based). The deterministic periodic control gives later inspection
in 16/16 eligible permutations at t=2,4,6,8, with and without offsets.
Final-quarter rates across the six public normal lives: inspect short
100%, wait long 83.33%, accurate after short inspection 91.06%.
Short-deadline inspection is still 20.18% blind, 66.67% skew, 29.58%
small. In skew, exactly the four initially inspecting lives still inspect
on every short trial. Satisfactory but inferior options can persist.
When all are deficient the trace can keep switching. Transfer fails 0/6.
The optimistic control passes 1/6, others 0/6. No new candidate needed
for a first attempt alone. No changes to the independent Gate 1 benchmark.

References for motivation only:
https://pubmed.ncbi.nlm.nih.gov/30824353/
https://pubmed.ncbi.nlm.nih.gov/25848004/
https://pubmed.ncbi.nlm.nih.gov/15826219/
https://pubmed.ncbi.nlm.nih.gov/23972393/
https://arxiv.org/abs/1812.05795
