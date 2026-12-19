"""E4: reference values of the judgement worlds. No candidate, no evolution.

    python E4-worlds.py

All worlds share the input/output of 05: x is a fair sign, the individual predicts y, then sees y in [-1, 1].
  tied    y = x * theta. theta is uniform in [-1, 1] and replaced with probability h after each observation.
          With probability rho the observation uses theta, else an independent uniform value.
  split   y = theta_plus when x = +1 and theta_minus when x = -1: two independent laws, each replaced with probability h.
Reference learners (hand-written, two numbers each):
  tied family    m <- c * m + a * (x * y); predicts x * m
  split family   one such m per sign of x, updated only when that sign is seen; predicts m[x]
"""

import numpy as np

rng = np.random.default_rng(4)
C = np.linspace(0.0, 1.0, 21)
A = np.linspace(0.0, 1.0, 21)
SKIP = 64


def world(kind, h, rho, lives, T):
    x = rng.integers(0, 2, (lives, T)) * 2 - 1
    y = np.empty((lives, T))
    th = rng.uniform(-1, 1, (lives, 2))
    for t in range(T):
        law = th[:, 0] * x[:, t] if kind == "tied" else np.where(x[:, t] > 0, th[:, 0], th[:, 1])
        real = rng.random(lives) < rho
        y[:, t] = np.where(real, law, rng.uniform(-1, 1, lives) * (x[:, t] if kind == "tied" else 1))
        for j in (0, 1):
            sw = rng.random(lives) < h
            th[:, j] = np.where(sw, rng.uniform(-1, 1, lives), th[:, j])
    return x, y


def tied(x, y, c, a):
    m, tot = np.zeros(len(x)), 0.0
    for t in range(x.shape[1]):
        if t >= SKIP:
            tot += ((y[:, t] - x[:, t] * m) ** 2).mean()
        m = c * m + a * x[:, t] * y[:, t]
    return tot / (x.shape[1] - SKIP)


def split(x, y, c, a):
    m, tot, rows = np.zeros((len(x), 2)), 0.0, np.arange(len(x))
    for t in range(x.shape[1]):
        s = (x[:, t] < 0).astype(int)
        if t >= SKIP:
            tot += ((y[:, t] - m[rows, s]) ** 2).mean()
        m[rows, s] = c * m[rows, s] + a * y[:, t]
    return tot / (x.shape[1] - SKIP)


def table(fn, data):
    return np.array([[[fn(x, y, c, a) for a in A] for c in C] for x, y in data])       # (conditions, C, A)


if __name__ == "__main__":
    lives, T = 2000, 576
    sets = {
        "evolution kind (h 1/8; rho 0.2, 0.8)": [("tied", 1 / 8, 0.2), ("tied", 1 / 8, 0.8)],
        "B: unseen reliabilities (h 1/8; rho 0.35, 0.5, 0.65)": [("tied", 1 / 8, r) for r in (0.35, 0.5, 0.65)],
        "D1: change frequency, equal lag-1 correlation": [("tied", 1 / 32, np.sqrt(0.315 / (31 / 32))), ("tied", 1 / 8, 0.6), ("tied", 1 / 2, np.sqrt(0.315 / 0.5))],
        "D2: one law per input sign (h 1/8; rho 0.5, 0.8)": [("split", 1 / 8, 0.5), ("split", 1 / 8, 0.8)],
    }
    for name, conds in sets.items():
        data = [world(k, h, r, lives, T) for k, h, r in conds]
        zero = np.array([(y[:, SKIP:] ** 2).mean() for _, y in data])
        tt, ss = table(tied, data), table(split, data)
        print(name)
        print("| condition | always zero | tied family, one setting for all | tied family, own setting | split family, one setting | split family, own setting |")
        ic = np.unravel_index(tt.mean(0).argmin(), tt.shape[1:])
        js = np.unravel_index(ss.mean(0).argmin(), ss.shape[1:])
        for i, (k, h, r) in enumerate(conds):
            io = np.unravel_index(tt[i].argmin(), tt.shape[1:])
            jo = np.unravel_index(ss[i].argmin(), ss.shape[1:])
            print(f"| h {h:.3f}, rho {r:.3f} | {zero[i]:.4f} | {tt[i][ic]:.4f} | {tt[i][io]:.4f} (c {C[io[0]]:.2f}, a {A[io[1]]:.2f}) |"
                  f" {ss[i][js]:.4f} | {ss[i][jo]:.4f} (c {C[jo[0]]:.2f}, a {A[jo[1]]:.2f}) |")
        print(f"| mean | {zero.mean():.4f} | {tt.mean(0)[ic]:.4f} (c {C[ic[0]]:.2f}, a {A[ic[1]]:.2f}) | {tt.min((1, 2)).mean():.4f} |"
              f" {ss.mean(0)[js]:.4f} (c {C[js[0]]:.2f}, a {A[js[1]]:.2f}) | {ss.min((1, 2)).mean():.4f} |", flush=True)
