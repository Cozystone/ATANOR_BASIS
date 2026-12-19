"""One more known-method control for the nonlinear family (2026-12-19). Still no candidate.

  subspace expansion       a fixed random nonlinear expansion applied only inside the subspace that the raw
                           time-lagged cross moment finds in this life, read (together with the raw input) by the
                           inverse-second-moment write with a surprise reset and a cross prior learned in the
                           expanded space.

The expansion is h = tanh(R P x) with P = Q Q' the projector on the found subspace (Astra's request): it does not
depend on the sign or rotation of the basis Q. P is re-estimated when the life has seen 1024, 2048, 4096, ... ticks;
the statistics of the expanded space are not restarted but fade (time constant `fade` ticks), and at each
re-estimate the read goes back to its prior.

Two versions, reported separately:
  told 8    the number of shared directions (8) is given. This is prior information no candidate will get:
            a reference control, not a main-line one.
  auto      the number is the smallest k whose top eigenvalues hold 90% of the positive spread (fixed beforehand).

A failure of this control is a limit of this fixed-basis method only; it does not prove a moving basis is needed.
"""

import numpy as np
from worlds import N
from controls import METHODS, STATE
from controls2 import SEEDED


def spread(C, A, vy, rho, ridge=1e-3, top=0):
    """Spread of laws in the given coordinates from the lagged cross moment, scaled so that the expected
    prior variance of a prediction, trace(S A), equals the variance of y seen so far.
    Done in whitened coordinates (A^-1/2 C A^-1/2): there the estimation noise is even in all directions, so
    cutting negative and trailing eigenvalues removes noise and not signal. Directions in which the features
    barely vary (eigenvalue of A below ridge x the largest) are left out."""
    d = len(A)
    flat = np.eye(d) * vy / max(np.trace(A), 1e-12)
    la, va = np.linalg.eigh((A + A.T) / 2)
    ok = la > ridge * la[-1]
    Wh = va[:, ok] / np.sqrt(la[ok])                          # d x r, whitening
    val, vec = np.linalg.eigh(Wh.T @ ((C + C.T) / 2) @ Wh)
    val = np.clip(val, 0, None)
    if top:
        val[:-top] = 0
    B = Wh @ vec
    if val.sum() <= 0:
        return flat, val, B
    S = (B * val) @ B.T
    S *= vy / max(np.trace(S @ A), 1e-12)
    return (1 - rho) * S + rho * flat, val, B


def sub_expand(L, rs, thresh, rho, gain, width, k=8, seed=0, keep=None, guess=0.05, ridge=1e-3, fade=20000, top=0):
    X, Y = L["X"], L["Y"]
    r = np.random.default_rng([seed, 11])
    R = r.normal(size=(width, N))
    scale = 1.0 / np.sqrt(width * (np.tanh(gain * r.normal(size=100000)) ** 2).mean())
    d = N + width
    Id, g2, out = np.eye(d), guess * guess, np.empty(len(Y))
    diag = dict(k=[], updates=0)

    def birth():
        return dict(w=np.zeros(d), P=Id.copy(), S=Id.copy(), C=np.zeros((d, d)), A=np.zeros((d, d)), zp=None, n=0,
                    Cx=np.zeros((N, N)), Ax=np.zeros((N, N)), zx=None, nx=0, vy=1.0, M=R * gain, Q=None)

    s_ = birth()
    for t in range(len(Y)):
        if rs[t]:
            s_ = birth()
        x, y = X[t], Y[t]
        f = np.concatenate([x, np.tanh(s_["M"] @ x) * scale])
        Pf = s_["P"] @ f
        s = max(f @ Pf, 0.0) + g2
        e = y - s_["w"] @ f
        out[t] = e * e
        if e * e > thresh * s:
            s_["w"], s_["P"] = np.zeros(d), s_["S"].copy()
            Pf = s_["P"] @ f
            s, e = f @ Pf + g2, y
        kk = Pf / s
        s_["w"] = s_["w"] + kk * e
        s_["P"] = s_["P"] - np.outer(kk, Pf)
        # statistics of the expanded space
        z = y * f
        s_["n"] += 1
        n = s_["n"]
        a = max(1.0 / n, 1.0 / fade)                              # older ticks fade: the subspace was coarser then
        s_["A"] += (np.outer(f, f) - s_["A"]) * a
        if s_["zp"] is not None:
            zz = np.outer(z, s_["zp"])
            s_["C"] += ((zz + zz.T) / 2 - s_["C"]) * max(1.0 / (n - 1), 1.0 / fade)
        s_["zp"] = z
        if n >= 1024 and n % 256 == 0:
            s_["S"] = spread(s_["C"], s_["A"], s_["vy"], rho, ridge, top)[0]
        # raw statistics, from which the subspace is found
        zx = y * x
        s_["nx"] += 1
        nx = s_["nx"]
        s_["vy"] += (y * y - s_["vy"]) / nx
        s_["Ax"] += (np.outer(x, x) - s_["Ax"]) / nx
        if s_["zx"] is not None:
            zz = np.outer(zx, s_["zx"])
            s_["Cx"] += ((zz + zz.T) / 2 - s_["Cx"]) / (nx - 1)
        s_["zx"] = zx
        if nx >= 1024 and nx & (nx - 1) == 0:
            _, val, vec = spread(s_["Cx"], s_["Ax"], s_["vy"], 0.0)
            if val.sum() > 0:
                if k:
                    kq = k
                else:
                    share = np.cumsum(val[::-1]) / val.sum()
                    kq = int(min(np.searchsorted(share, 0.9) + 1, N))
                Q = np.linalg.qr(vec[:, -kq:])[0]
                s_["Q"] = Q
                s_["M"] = (R @ Q) @ Q.T * gain * np.sqrt(N / kq)
                s_["zp"] = None
                s_["w"], s_["P"] = np.zeros(d), s_["S"].copy()
                if not rs.any():
                    diag["k"].append(kq)
                    diag["updates"] += 1
    if keep is not None:
        keep["S"], keep["Q"], keep["diag"] = s_["S"], s_["Q"], diag
    return out


def asym_expand(L, rs, thresh, rho, lam, k=8, width=256, gain=1.0, seed=0, keep=None, guess=0.05):
    """Asymmetric route (Astra, 2026-12-19; instrumental-variable regression, a known method).
    Target d = y_t y_{t-1} x' for both orders of every neighbouring pair, regressed (ridge) on the expanded features
    of the other member of the pair; in expectation the fit is p B f(x): the shared nonlinear features up to a
    linear map. The fit is cut to the found subspace (k numbers). The read is the inverse-second-moment write on
    [x, h] with a cross prior learned in those N + k coordinates, a surprise reset and its own noise estimate.
    The subspace, the fit and the read's coordinates are renewed when the life has seen 1024, 2048, 4096, ... ticks."""
    X, Y = L["X"], L["Y"]
    r = np.random.default_rng([seed, 11])
    R = r.normal(size=(width, N))
    scale = 1.0 / np.sqrt(width * (np.tanh(gain * r.normal(size=100000)) ** 2).mean())
    m, kmax = N + width, N
    out = np.empty(len(Y))
    diag = dict(k=[], updates=0)

    def reader(d):
        return dict(d=d, w=np.zeros(d), P=np.eye(d), S=np.eye(d), C=np.zeros((d, d)), A=np.zeros((d, d)), zp=None,
                    n=0, g2=guess * guess, age=0)

    def birth():
        return dict(rd=reader(N), W=None, Q=None, M=R * gain, G=np.zeros((m, m)), D=np.zeros((m, N)), n=0,
                    Cx=np.zeros((N, N)), Ax=np.zeros((N, N)), vy=1.0, px=None, pphi=None, py=0.0)

    s_ = birth()
    for t in range(len(Y)):
        if rs[t]:
            s_ = birth()
        x, y = X[t], Y[t]
        phi = np.concatenate([x, np.tanh(s_["M"] @ x) * scale])
        rd = s_["rd"]
        f = x if s_["W"] is None else np.concatenate([x, s_["W"] @ phi])
        Pf = rd["P"] @ f
        s = max(f @ Pf, 0.0) + rd["g2"]
        e = y - rd["w"] @ f
        out[t] = e * e
        if e * e > thresh * s and rd["age"] >= 8:
            rd["w"], rd["P"], rd["age"] = np.zeros(rd["d"]), rd["S"].copy(), 0
            Pf = rd["P"] @ f
            s, e = f @ Pf + rd["g2"], y
        elif rd["age"] >= 16:
            rd["g2"] = min(max(rd["g2"] + (e * e - (s - rd["g2"]) - rd["g2"]) / 500, 1e-4), 4.0)
        rd["age"] += 1
        kk = Pf / s
        rd["w"] = rd["w"] + kk * e
        rd["P"] = rd["P"] - np.outer(kk, Pf)
        z = y * f
        rd["n"] += 1
        a = max(1.0 / rd["n"], 1.0 / 20000)
        rd["A"] += (np.outer(f, f) - rd["A"]) * a
        if rd["zp"] is not None:
            zz = np.outer(z, rd["zp"])
            rd["C"] += ((zz + zz.T) / 2 - rd["C"]) * a
        rd["zp"] = z
        if rd["n"] >= 1024 and rd["n"] % 256 == 0:
            rd["S"] = spread(rd["C"], rd["A"], s_["vy"], rho, 1e-3)[0]
        # life statistics: raw cross moment (for the subspace) and the asymmetric regression
        s_["n"] += 1
        n = s_["n"]
        s_["vy"] += (y * y - s_["vy"]) / n
        s_["Ax"] += (np.outer(x, x) - s_["Ax"]) / n
        b = 1.0 / n                                               # plain running mean: every tick of the life counts
        s_["G"] += (np.outer(phi, phi) - s_["G"]) * b
        if s_["px"] is not None:
            yy = y * s_["py"]
            zz = yy * np.outer(x, s_["px"])
            s_["Cx"] += ((zz + zz.T) / 2 - s_["Cx"]) / (n - 1)
            s_["D"] += (yy * (np.outer(phi, s_["px"]) + np.outer(s_["pphi"], x)) / 2 - s_["D"]) * b
        s_["px"], s_["pphi"], s_["py"] = x, phi, y
        if n >= 1024 and n & (n - 1) == 0:
            _, val, B = spread(s_["Cx"], s_["Ax"], s_["vy"], 0.0)
            if val.sum() > 0:
                if k:
                    kq = k
                else:
                    share = np.cumsum(val[::-1]) / val.sum()
                    kq = int(min(np.searchsorted(share, 0.9) + 1, kmax))
                Q = np.linalg.qr(B[:, -kq:])[0]
                G = s_["G"]
                W = np.linalg.solve(G + lam * np.trace(G) / m * np.eye(m), s_["D"] @ Q).T      # kq x m
                hs = np.sqrt(max(np.trace(W @ G @ W.T), 1e-12))
                s_["W"], s_["Q"] = W / hs, Q
                s_["M"] = (R @ Q) @ Q.T * gain * np.sqrt(N / kq)
                g2 = rd["g2"]
                s_["rd"] = reader(N + kq)
                s_["rd"]["g2"] = g2
                if not rs.any():
                    diag["k"].append(kq)
                    diag["updates"] += 1
    if keep is not None:
        keep["S"], keep["Q"], keep["diag"] = s_["rd"]["S"], s_["Q"], diag
    return out


GRID = [dict(thresh=a, rho=b, lam=c) for a in (9, 16) for b in (0.02, 0.1) for c in (0.03, 0.1)]
METHODS["asymmetric expansion (told 8)"] = (asym_expand, [dict(g, k=8) for g in GRID])
METHODS["asymmetric expansion (auto)"] = (asym_expand, [dict(g, k=0) for g in GRID])
for _n in ("asymmetric expansion (told 8)", "asymmetric expansion (auto)"):
    SEEDED.add(_n)
    STATE[_n] = (N + 256) ** 2 + (N + 256) * N + 256 * N + 2 * N * N + 4 * (2 * N) ** 2
