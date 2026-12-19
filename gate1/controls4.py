"""Known change-point reader as a control (2026-12-19). Not a candidate.

  cross prior + run-length heads   the learned cross prior of controls2 (lag window 32), read by a pruned run-length
                                   filter (Adams & MacKay 2007; keep the best few hypotheses, Fearnhead & Liu 2007)
                                   instead of the single surprise reset. Each hypothesis is "the law began r ticks
                                   ago" with its own regression; every tick a fresh hypothesis starts from the prior
                                   with mass `hazard`; when there are more than `heads`, the least likely is dropped.
                                   Its own noise level is fitted from the errors of hypotheses older than 16 ticks.
"""

import numpy as np
from worlds import N
from controls import METHODS, STATE
from controls2 import cross_spread

HEADS = 6


def rls_heads(L, rs, hazard, rho, heads=HEADS, lags=32, guess=0.05, keep=None):
    X, Y = L["X"], L["Y"]
    d, out = N, np.empty(len(Y))

    def birth():
        return (np.zeros((heads + 1, d)), np.zeros((heads + 1, d, d)), np.zeros(heads + 1), np.zeros(heads + 1, int), 0,
                np.eye(d), np.zeros((d, d)), np.zeros((d, d)), 0, guess * guess, np.zeros((lags, d)), np.zeros(d), 0)

    m, P, p, age, k, S, C, A, n, g2, ring, zsum, ri = birth()
    for t in range(len(Y)):
        if rs[t]:
            m, P, p, age, k, S, C, A, n, g2, ring, zsum, ri = birth()
        f, y = X[t], Y[t]
        m[k], P[k], age[k] = 0.0, S, 0                        # the fresh hypothesis
        prior = np.append((1 - hazard) * p[:k], hazard) if k else np.ones(1)
        mu = m[:k + 1] @ f
        out[t] = (y - prior @ mu) ** 2
        Pf = P[:k + 1] @ f
        s = np.maximum(Pf @ f, 0.0) + g2
        e = y - mu
        logp = np.log(prior + 1e-300) - 0.5 * (e * e / s + np.log(s))
        post = np.exp(logp - logp.max())
        post /= post.sum()
        old = age[:k + 1] >= 16
        if old.any() and post[old].sum() > 0.5:               # noise level from what settled hypotheses cannot explain
            w = post * old
            g2 = min(max(g2 + ((w @ (e * e - (s - g2))) / w.sum() - g2) / 500, 1e-4), 4.0)
        gain = Pf / s[:, None]
        m[:k + 1] += gain * e[:, None]
        P[:k + 1] -= gain[:, :, None] * Pf[:, None, :]
        age[:k + 1] += 1
        if k == heads:                                        # drop the least likely, keep the rest in place
            j = int(np.argmin(post))
            if j != k:
                m[j], P[j], age[j], post[j] = m[k], P[k], age[k], post[k]
            p[:k] = post[:k] / post[:k].sum()
        else:
            k += 1
            p[:k] = post
        z = y * f
        n += 1
        A += (np.outer(f, f) - A) / n
        if n > 1:
            zz = np.outer(z, zsum / min(n - 1, lags))
            C += ((zz + zz.T) / 2 - C) / (n - 1)
        zsum += z - ring[ri]
        ring[ri] = z
        ri = (ri + 1) % lags
        if n >= 1024 and n % 256 == 0:
            S = cross_spread(C, A, rho, d)
    if keep is not None:
        keep["S"] = S
    return out


NAME = "cross prior + run-length heads"
METHODS[NAME] = (rls_heads, [dict(hazard=a, rho=b) for a in (0.005, 0.01, 0.02) for b in (0.02, 0.1)])
STATE[NAME] = (HEADS + 1) * (N + N * N) + 3 * N * N + 32 * N + 2
