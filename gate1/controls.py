"""Known methods for gate 1. None is a candidate; each stands for one existing explanation.

Every function lives one life: it predicts y from x, then sees y. `rs[t]` is True where the evaluator puts
the learner back to birth (the reset copy); it is all False for the living individual. Returns squared errors.
One sample's loss is used once, at the tick it arrives (no replay).
"""

import numpy as np
from worlds import N

I = np.eye(N)


def lms(L, rs, eta):
    """Delta rule."""
    X, Y = L["X"], L["Y"]
    w, out = np.zeros(N), np.empty(len(Y))
    for t in range(len(Y)):
        if rs[t]:
            w[:] = 0
        x = X[t]
        e = Y[t] - w @ x
        out[t] = e * e
        w += eta * e * x
    return out


def idbd(L, rs, eta0, theta):
    """Delta rule with a step size per connection that grows where past and present errors agree (Sutton 1992)."""
    X, Y = L["X"], L["Y"]
    b0 = np.log(eta0)
    w, h, beta, out = np.zeros(N), np.zeros(N), np.full(N, b0), np.empty(len(Y))
    lo, hi = np.log(1e-3), np.log(float(N))
    for t in range(len(Y)):
        if rs[t]:
            w[:], h[:], beta[:] = 0, 0, b0
        x = X[t]
        e = Y[t] - w @ x
        out[t] = e * e
        beta = np.clip(beta + theta * N * e * x * h, lo, hi)      # N: inputs have size 1/sqrt(N) per entry
        a = np.exp(beta)
        s = a @ (x * x)
        if s > 1:
            a = a / s
        step = a * e * x
        w += step
        h = h * np.maximum(0.0, 1 - a * x * x) + step
    return out


def law_spread(M, rho):
    """Covariance of the laws from the joint statistic E[y^2 x x'] for x uniform on the unit sphere."""
    S = (N * (N + 2) * M - N * np.trace(M) * I) / 2
    val, vec = np.linalg.eigh((S + S.T) / 2)
    val = np.clip(val, 0, None)
    if val.sum() <= 0:
        return I.copy()
    S = (vec * (val * N / val.sum())) @ vec.T
    return (1 - rho) * S + rho * I


def rls(L, rs, lam=1.0, thresh=None, learn_prior=False, rho=0.1, guess=0.05, keep=None):
    """Inverse-second-moment write.
    lam < 1          fixed forgetting
    thresh           on a surprise (squared error above thresh x its expected size) go back to the prior
    learn_prior      the prior it goes back to is the spread of laws estimated in this life from E[y^2 x x']
    """
    X, Y = L["X"], L["Y"]
    g2, out = guess * guess, np.empty(len(Y))
    w, P, S, M, n = np.zeros(N), I.copy(), I.copy(), np.zeros((N, N)), 0
    for t in range(len(Y)):
        if rs[t]:
            w, P, S, M, n = np.zeros(N), I.copy(), I.copy(), np.zeros((N, N)), 0
        x, y = X[t], Y[t]
        Px = P @ x
        s = max(x @ Px, 0.0) + g2
        e = y - w @ x
        out[t] = e * e
        if thresh is not None and e * e > thresh * s:
            w, P = np.zeros(N), S.copy()
            Px = P @ x
            s, e = x @ Px + g2, y
        k = Px / s
        w = w + k * e
        P = P - np.outer(k, Px)
        if lam < 1:
            P = (P + P.T) / (2 * lam)                              # kept symmetric: forgetting amplifies round-off
            top = P.diagonal().max()
            if top > 4:                                            # no direction more uncertain than 4x the prior
                P *= 4 / top
        if learn_prior:
            n += 1
            M += (y * y * np.outer(x, x) - M) / n
            if n >= 1024 and n % 256 == 0:
                S = law_spread(M, rho)
    if keep is not None:
        keep["S"] = S
    return out


def mlp(L, rs, lr, gain, width=64, seed=0):
    """One hidden layer trained by backprop on each new sample."""
    X, Y = L["X"] * np.sqrt(N), L["Y"]
    r = np.random.default_rng([seed, 7])
    W0 = r.normal(size=(width, N)) * gain / np.sqrt(N)
    W, b, v, out = W0.copy(), np.zeros(width), np.zeros(width), np.empty(len(Y))
    for t in range(len(Y)):
        if rs[t]:
            W, b, v = W0.copy(), np.zeros(width), np.zeros(width)
        z = X[t]
        a = np.tanh(W @ z + b)
        e = Y[t] - v @ a
        out[t] = e * e
        d = e * v * (1 - a * a)
        v += lr * e * a / width
        W += lr * np.outer(d, z) / N
        b += lr * d / N
    return out


def gru(L, rs, lr, seed=0, hidden=64, every=4, window=32):
    """One-life recurrent net with a spread of time scales at birth. It gets x, and the last x and y.
    Every `every` ticks it learns from those ticks' errors only; up to `window` past inputs are kept as the path
    the gradient runs along."""
    import math
    import torch as t
    from torch import nn
    t.set_num_threads(1)
    t.manual_seed(seed)
    X = t.as_tensor(L["X"] * np.sqrt(N), dtype=t.float32)
    Y = t.as_tensor(L["Y"], dtype=t.float32)

    def birth():
        net, head = nn.GRU(2 * N + 1, hidden), nn.Linear(hidden, 1)
        with t.no_grad():
            span = t.exp(t.linspace(0, math.log(256.0), hidden))
            net.bias_hh_l0[hidden:2 * hidden] = t.log((span - 1).clamp_min(1e-3))
        return net, head

    net, head = birth()
    start = [{k: v.clone() for k, v in m.state_dict().items()} for m in (net, head)]
    params = list(net.parameters()) + list(head.parameters())
    opt = t.optim.Adam(params, lr=lr)
    h, last = t.zeros(1, 1, hidden), t.zeros(N + 1)
    ins, hs, out = [], [], np.empty(len(Y))
    for i in range(len(Y)):
        if rs[i]:
            net.load_state_dict(start[0])
            head.load_state_dict(start[1])
            opt = t.optim.Adam(params, lr=lr)
            h, last, ins, hs = t.zeros(1, 1, hidden), t.zeros(N + 1), [], []
        x = t.cat([X[i], last])
        ins.append(x)
        hs.append(h)
        with t.no_grad():
            o, h = net(x[None, None], h)
            e = float(Y[i] - head(o)[0, 0, 0])
        out[i] = e * e
        last = t.cat([X[i], Y[i:i + 1]])
        ins, hs = ins[-window:], hs[-window:]
        if (i + 1) % every == 0 and len(ins) >= every:
            o, _ = net(t.stack(ins)[:, None], hs[0])
            pred = head(o)[-every:, 0, 0]
            loss = ((pred - Y[i + 1 - every:i + 1]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
    return out


METHODS = {
    "delta": (lms, [dict(eta=e) for e in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0)]),
    "step sizes": (idbd, [dict(eta0=a, theta=b) for a in (0.01, 0.03, 0.1, 0.3, 1.0) for b in (0.0003, 0.001, 0.003, 0.03)]),
    "forgetting": (rls, [dict(lam=v) for v in (0.95, 0.98, 0.99, 0.995, 0.999, 0.9995, 0.9999, 1.0)]),
    "surprise reset": (rls, [dict(thresh=v) for v in (2, 4, 9, 16, 36, 64, 144, 400)]),
    "learned prior": (rls, [dict(thresh=a, learn_prior=True, rho=b) for a in (2, 4, 9, 16, 64) for b in (0.02, 0.1, 0.3)]),
    "mlp": (mlp, [dict(lr=a, gain=b) for a in (0.1, 0.3, 1.0, 3.0, 10.0) for b in (0.125, 0.25, 0.5, 1.0)]),
    "gru": (gru, [dict(lr=a) for a in (1e-3, 3e-3, 1e-2)]),
}
STATE = {"delta": N, "step sizes": 3 * N, "forgetting": N + N * N, "surprise reset": N + N * N,
         "learned prior": N + 3 * N * N, "mlp": 64 * N + 128, "gru": 3 * 64 * (2 * N + 1 + 64) + 6 * 64 + 65}
