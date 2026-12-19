# What can be scored without knowing a boundary?

For a sampled update, keep its two endpoint versions frozen while the live trace evolves.
The comparison is of adding one feature to a fixed one-contact kernel. For B preceding C,
R=y_C−K(B,C)y_B and d=η y_B q(B)q(C). Added gain is 2Rd−d². The difference after
minus before is (d_after−d_before)(2R−d_before−d_after). No replay is needed.

Condition on both tags, fixed world features and the schedule. Assume the test laws
are independent of tag creation, iid across segments, iid inputs and noises, and at
most one transition among test observations. Each pair has the same mean G within
a segment and H across segments. Hence S12+S23−S13 has conditional mean G, even
for a nonstationary transition hazard. This holds separately for both versions.
A growing quarantine of one epoch of length 3(j+1) eventually exceeds any fixed
finite maximum lifetime. It does not identify the earliest valid score. No such
claim holds in general for unbounded durations, reused laws or live moving targets.
The evolving stream is not reset. This measures past revisions, not the current one.

For n≥3 samples, use w_ij = 6(n−2(j−i))/(n(n−1)(n−2)), i<j. Their sum is 1 by
summing by distance. For each cut, crossing edges have zero sum by reflection.
Thus all weighted pair scores cancel the unknown H term. This minimizes squared
weight norm among weights with unit mass and zero crossing sums: w is a linear
combination of the constraint rows (distance counts cuts), so it is orthogonal
to any feasible difference. This does not minimize variance of dependent products.
For n=8 the unscaled integer weights have mass 56 and energy 448. Only the cross
term needs these weights: the penalty y_B²(2ηK q_B q_C + η²q_B²q_C²) has the same
mean within and across under those assumptions, so we use its adjacent average.
For z_i=y_i q_i the contribution at j before normalization is
z_j ((n−2j) sum_{i<j} z_i + 2 sum_{i<j} i z_i). Requires two scalar traces per
version plus running sums and an adjacent-pair kernel signal. A fixed feature
vector copy costs its full dimension. Epoch and block positions are private
counters unrelated to the world's boundaries.

Lean 4.19.0 Std: lean SelfCredit.lean. The file checks integer identities, the
cut reflection, and the concrete 8-node sums by kernel reduction. It does not
formalize the probabilistic assumptions, convergence, or actual Python execution.
Related work: https://arxiv.org/abs/1110.2529 https://arxiv.org/abs/2110.00115
https://arxiv.org/abs/2202.00263 https://arxiv.org/abs/2002.02835
