"""Reference learners for gate 1. None of them is a candidate.

    python ideal.py            # short world check: is there room to grow in each family?

  ideal, boundaries known     knows what the family shares (its feature coordinates, noise, change statistics)
                              and when laws change; exact Bayesian linear regression restarted at each change
  ideal, boundaries unknown   the same knowledge except the change times; exact run-length filter
  blind newborn               knows nothing of the family: least squares on raw x with prior N(0, I) and a
                              default noise guess, put back to birth at each change (so it IS told the changes)
The gap blind newborn -> ideal(known) is the room a living learner could grow into.
The gap ideal(known) -> ideal(unknown) is the least cost of noticing a change without being told.
"""

import json
import sys
import time
from pathlib import Path
import numpy as np
from worlds import World, FAMILIES, first_contacts

GUESS = 0.05                      # the blind newborn's noise guess; the true default of four families


def regress(F, Y, pos, noise):
    """Bayesian linear regression, prior N(0, I), restarted where pos == 0. Returns squared prediction errors."""
    d, var = F.shape[1], max(noise, 1e-3) ** 2
    out = np.empty(len(Y))
    for t in range(len(Y)):
        if pos[t] == 0:
            m, P = np.zeros(d), np.eye(d)
        f = F[t]
        Pf = P @ f
        e = Y[t] - m @ f
        out[t] = e * e
        k = Pf / (f @ Pf + var)
        m = m + k * e
        P = P - np.outer(k, Pf)
    return out


def run_length(F, Y, noise, span):
    """Exact filter over 'ticks since the last change' for lengths uniform on span. Never told a change."""
    d, var, (a, b) = F.shape[1], max(noise, 1e-3) ** 2, span
    r = np.arange(b + 1)
    hazard = np.where(r >= a, 1.0 / np.maximum(b - r + 1, 1), 0.0)
    hazard[b] = 1.0
    p = np.zeros(b + 1)
    p[0] = 1.0
    m, P = np.zeros((b + 1, d)), np.tile(np.eye(d), (b + 1, 1, 1))
    out = np.empty(len(Y))
    for t in range(len(Y)):
        if t:
            fresh = float(p @ hazard)
            p = p * (1 - hazard)
            p[0] += fresh
        f = F[t]
        Pf = P @ f
        mu = m @ f
        s = Pf @ f + var
        out[t] = (Y[t] - p @ mu) ** 2
        logp = np.log(p + 1e-300) - 0.5 * (Y[t] - mu) ** 2 / s - 0.5 * np.log(s)      # in logs: a wrong noise guess must not underflow
        p = np.exp(logp - logp.max())
        p /= p.sum()
        k = Pf / s[:, None]
        m = m + k * (Y[t] - mu)[:, None]
        P = P - k[:, :, None] * Pf[:, None, :]
        p = np.roll(p, 1)                                   # one more tick in every run
        m, P = np.roll(m, 1, axis=0), np.roll(P, 1, axis=0)
        p[0], m[0], P[0] = 0.0, 0.0, np.eye(d)
        p /= p.sum()
    return out


def check(family, seed, laws):
    w = World(family, seed, laws)
    L = w.life()
    known = first_contacts(regress(L["F"], L["Y"], L["pos"], w.noise), L)
    unknown = first_contacts(run_length(L["F"], L["Y"], w.noise, w.span), L)
    blind = first_contacts(regress(L["X"], L["Y"], L["pos"], GUESS), L)
    return dict(family=family, seed=seed, laws=laws, ticks=len(L["Y"]), noise=round(w.noise, 3), span=w.span,
                ideal_known=float(known.mean()), ideal_unknown=float(unknown[1:].mean()),
                blind_newborn=float(blind.mean()), room=float(blind.mean() / known.mean()),
                notice_cost=float(unknown[1:].mean() - known[1:].mean()))


if __name__ == "__main__":
    laws = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rows = []
    for family in FAMILIES:
        for seed in (1, 2, 3):
            t0 = time.time()
            row = check(family, seed, laws)
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print(row, flush=True)
    Path(__file__).with_name("out").mkdir(exist_ok=True)
    (Path(__file__).with_name("out") / "world_check.json").write_text(json.dumps(rows, indent=1) + chr(10))
