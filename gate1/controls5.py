"""Second-order known method as a control (2026-12-19). Not a candidate.

  quadratic cross prior + run-length heads
      The same lagged cross statistic as controls2, taken on the inputs expanded to degree 2 (the 32 inputs and their
      528 pairwise products, centred), then the same pruned run-length reader as controls4 inside the directions found.
      An even feature (u * u) has no linear correlation with x, but it is exactly linear in the pairwise products, so a
      family built on such features has a shared low-dimensional structure in this expanded space.
      Statistics are gathered in blocks of `chunk` ticks and use only ticks already seen. In whitened coordinates the
      cross statistic of pure noise has a semicircle spectrum; its edge is read from the median absolute eigenvalue and
      directions above `edge` times it are kept (at most `cap`). Their eigenvalues, scaled to the running variance of y,
      are the prior. Until a direction is found it reads the raw inputs with prior I.
"""

import numpy as np
from worlds import N
from controls import METHODS, STATE

HEADS, CAP = 6, 64
IU = np.triu_indices(N)
D = N + len(IU[0])


def poly2(X):
    return np.hstack([X, X[:, IU[0]] * X[:, IU[1]]])


def basis(A, C, n, vary, edge, cap):
    """Whiten, read the noise edge from the bulk, keep what stands above it. Returns (map to kept coordinates, prior)."""
    val, vec = np.linalg.eigh(A / n)
    ok = val > 1e-8 * val[-1]                                    # |x| = 1 makes one direction of the products constant
    W = vec[:, ok] / np.sqrt(val[ok])
    S = W.T @ ((C + C.T) / (2 * n)) @ W
    lam, q = np.linalg.eigh(S)
    radius = np.median(np.abs(lam)) / 0.404                      # median |eigenvalue| of a semicircle = 0.404 * radius
    top = np.flatnonzero(lam > edge * radius)[-cap:]
    if not len(top):
        return None, None, 0
    return W @ q[:, top], lam[top] * vary / lam[top].sum(), len(top)


def quad_heads(L, rs, hazard, edge, heads=HEADS, lags=32, guess=0.05, chunk=2048, cap=CAP, keep=None):
    X, Y = L["X"], L["Y"]
    assert not rs.any(), "living copy only"
    T, out = len(Y), np.empty(len(Y))
    A, C, n, ysq = np.zeros((D, D)), np.zeros((D, D)), 0, 0.0
    msum, mcount, carry = np.zeros(D), 0, np.zeros((lags, D))
    U, prior, g2, ranks = None, np.ones(N), guess * guess, []
    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        raw = poly2(X[t0:t1])
        Phi = raw - (msum / mcount if mcount else 0.0)
        G = X[t0:t1] if U is None else Phi @ U
        d = G.shape[1]
        m, P, p, age, k = np.zeros((heads + 1, d)), np.zeros((heads + 1, d, d)), np.zeros(heads + 1), np.zeros(heads + 1, int), 0
        S = np.diag(prior)
        for i in range(t1 - t0):                                 # the reader of controls4, in the kept coordinates
            f, y = G[i], Y[t0 + i]
            m[k], P[k], age[k] = 0.0, S, 0
            pr = np.append((1 - hazard) * p[:k], hazard) if k else np.ones(1)
            mu = m[:k + 1] @ f
            out[t0 + i] = (y - pr @ mu) ** 2
            Pf = P[:k + 1] @ f
            s = np.maximum(Pf @ f, 0.0) + g2
            e = y - mu
            logp = np.log(pr + 1e-300) - 0.5 * (e * e / s + np.log(s))
            post = np.exp(logp - logp.max())
            post /= post.sum()
            old = age[:k + 1] >= 16
            if old.any() and post[old].sum() > 0.5:
                w = post * old
                g2 = min(max(g2 + ((w @ (e * e - (s - g2))) / w.sum() - g2) / 500, 1e-4), 4.0)
            gain = Pf / s[:, None]
            m[:k + 1] += gain * e[:, None]
            P[:k + 1] -= gain[:, :, None] * Pf[:, None, :]
            age[:k + 1] += 1
            if k == heads:
                j = int(np.argmin(post))
                if j != k:
                    m[j], P[j], age[j], post[j] = m[k], P[k], age[k], post[k]
                p[:k] = post[:k] / post[:k].sum()
            else:
                k += 1
                p[:k] = post
        if mcount:                                               # statistics of the block just lived (centred by earlier blocks)
            Z = Y[t0:t1, None] * Phi
            cs = np.vstack([np.zeros((1, D)), np.cumsum(np.vstack([carry, Z]), axis=0)])
            C += Z.T @ ((cs[lags:lags + len(Z)] - cs[:len(Z)]) / lags)
            A += Phi.T @ Phi
            n += len(Z)
            ysq += float(Y[t0:t1] @ Y[t0:t1])
            carry = np.vstack([carry, Z])[-lags:]
        msum += raw.sum(0)
        mcount += len(raw)
        if n >= 2 * chunk:
            U2, prior2, r = basis(A, C, n, ysq / n, edge, cap)
            ranks.append(r)
            U, prior = (U2, prior2) if r else (None, np.ones(N))  # nothing above the noise: back to the raw inputs
    if keep is not None:
        keep["ranks"], keep["U"] = ranks, U
    return out


NAME = "quadratic cross prior + run-length heads"
METHODS[NAME] = (quad_heads, [dict(hazard=a, edge=b) for a in (0.005, 0.01, 0.02) for b in (1.0, 1.5)])
STATE[NAME] = 2 * D * D + D * CAP + (HEADS + 1) * (CAP + CAP * CAP) + 32 * D + D + 3
