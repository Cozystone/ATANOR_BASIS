"""Stronger known methods for the nonlinear family, added after the first pre-measurement. Still no candidate.

  cross prior              spread of laws from the time-lagged cross moment of z = y * features (Astra's control 2):
                           C = mean of sym(z_t z_{t-1}'). Inside one law E[C] = mu mu'; across a change it is 0, so no
                           change signal is needed. Spread of laws = A^-1 C A^-1 with A = E[features features'].
                           Negative eigenvalues from finite samples are set to 0 (fixed beforehand).
  expansion                a fixed random nonlinear expansion (never trained) read by the inverse-second-moment write
                           with a surprise reset. Shows what a nonlinear basis alone buys.
  expansion + cross prior  both: the prior the read goes back to is learned in this life, in the expanded space.
"""

import numpy as np
from worlds import N
from controls import METHODS, STATE

WIDTH = 128


def cross_spread(C, A, rho, d):
    Ai = np.linalg.pinv(A + 1e-6 * np.trace(A) / d * np.eye(d))
    S = Ai @ C @ Ai
    val, vec = np.linalg.eigh((S + S.T) / 2)
    val = np.clip(val, 0, None)
    if val.sum() <= 0:
        return np.eye(d)
    S = (vec * (val * d / val.sum())) @ vec.T
    return (1 - rho) * S + rho * np.eye(d)


def rls_feat(L, rs, thresh, rho=0.1, cross=False, expand=0, gain=1.0, seed=0, keep=None, guess=0.05, adapt=False, lags=1):
    X, Y = L["X"], L["Y"]
    if expand:
        r = np.random.default_rng([seed, 9])
        R = r.normal(size=(expand, N)) * gain * np.sqrt(N)
        probe = r.normal(size=(4096, N))
        probe /= np.linalg.norm(probe, axis=1, keepdims=True)
        scale = 1.0 / np.sqrt((np.tanh(probe @ R.T) ** 2).sum(1).mean())
    d = expand or N
    Id, g2, out = np.eye(d), guess * guess, np.empty(len(Y))
    w, P, S, C, A, zp, n = np.zeros(d), Id.copy(), Id.copy(), np.zeros((d, d)), np.zeros((d, d)), None, 0
    age = 0                                                   # ticks since it last went back to the prior
    ring, zsum, ri = np.zeros((lags, d)), np.zeros(d), 0      # the last `lags` values of z and their sum
    for t in range(len(Y)):
        if rs[t]:
            w, P, S, C, A, zp, n = np.zeros(d), Id.copy(), Id.copy(), np.zeros((d, d)), np.zeros((d, d)), None, 0
            g2, age = guess * guess, 0
            ring, zsum, ri = np.zeros((lags, d)), np.zeros(d), 0
        f = np.tanh(R @ X[t]) * scale if expand else X[t]
        y = Y[t]
        Pf = P @ f
        s = max(f @ Pf, 0.0) + g2
        e = y - w @ f
        out[t] = e * e
        if e * e > thresh * s and (not adapt or age >= 8):
            w, P, age = np.zeros(d), S.copy(), 0
            Pf = P @ f
            s, e = f @ Pf + g2, y
        elif adapt and age >= 16:                             # its own noise level, from errors the model cannot explain
            g2 = min(max(g2 + (e * e - (s - g2) - g2) / 500, 1e-4), 4.0)
        age += 1
        k = Pf / s
        w = w + k * e
        P = P - np.outer(k, Pf)
        if cross:
            z = y * f
            n += 1
            A += (np.outer(f, f) - A) / n
            if zp is not None:                                # with lags > 1: every one of the last `lags` ticks is a partner
                zz = np.outer(z, zsum / min(n - 1, lags))
                C += ((zz + zz.T) / 2 - C) / (n - 1)
            zp = z
            zsum += z - ring[ri]
            ring[ri] = z
            ri = (ri + 1) % lags
            if n >= 1024 and n % 256 == 0:
                S = cross_spread(C, A, rho, d)
    if keep is not None:
        keep["S"] = S
    return out


def overlap(S, basis):
    """Share of the true shared directions found in the top directions of a learned spread (evaluator only).
    1 = all found; chance = (number of true directions) / N."""
    q, _ = np.linalg.qr(basis)
    k = q.shape[1]
    val, vec = np.linalg.eigh((S + S.T) / 2)
    return float(((q.T @ vec[:, -k:]) ** 2).sum() / k)


METHODS["cross prior"] = (rls_feat, [dict(thresh=a, rho=b, cross=True) for a in (4, 9, 16, 36) for b in (0.02, 0.1, 0.3)])
METHODS["expansion"] = (rls_feat, [dict(thresh=a, gain=b, expand=WIDTH) for a in (4, 9, 16, 36) for b in (0.5, 1.0, 2.0)])
METHODS["expansion + cross prior"] = (rls_feat, [dict(thresh=a, rho=b, gain=c, cross=True, expand=WIDTH)
                                                 for a in (9, 16) for b in (0.02, 0.1, 0.3) for c in (0.5, 1.0, 2.0)])
STATE.update({"cross prior": N + 4 * N * N, "expansion": WIDTH + WIDTH ** 2 + WIDTH * N,
              "expansion + cross prior": WIDTH + 4 * WIDTH ** 2 + WIDTH * N})
SEEDED = {"mlp", "gru", "expansion", "expansion + cross prior"}
METHODS["cross prior + noise"] = (rls_feat, [dict(thresh=a, rho=b, cross=True, adapt=True) for a in (4, 9, 16, 36) for b in (0.02, 0.1, 0.3)])
STATE["cross prior + noise"] = N + 4 * N * N + 2
NEW = ("cross prior", "expansion", "expansion + cross prior")
for _l in (8, 32):                                          # 2026-12-19: lag window (average over the last L partners)
    METHODS[f"cross prior + noise, {_l} lags"] = (rls_feat, [dict(thresh=a, rho=b, cross=True, adapt=True, lags=_l)
                                                             for a in (4, 9, 16, 36) for b in (0.02, 0.1, 0.3)])
    METHODS[f"cross prior, {_l} lags"] = (rls_feat, [dict(thresh=a, rho=b, cross=True, lags=_l)
                                                     for a in (4, 9, 16, 36) for b in (0.02, 0.1, 0.3)])
    STATE[f"cross prior + noise, {_l} lags"] = N + 4 * N * N + 2 + _l * N
    STATE[f"cross prior, {_l} lags"] = N + 4 * N * N + _l * N
