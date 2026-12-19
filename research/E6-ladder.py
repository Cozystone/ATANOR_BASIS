"""E6: the proposed second world (07), its ladder of reference predictors, and a hand-wired sensor in the 05/06 grammar.

    python E6-ladder.py

World: y = 0.2 x + 0.4 U + 0.4 x V.  U and V are independent laws (uniform in [-1, 1], replaced with probability 1/8
after each observation), each seen truly with probability rho, else as an independent uniform value. x is a fair sign.
No evolution here. The hand-wired genome is a diagnostic, not a candidate.
"""

import importlib.util
import struct
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("judge", __file__.replace("E6-ladder.py", "E5-judge.py"))
J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
DEV = "cuda"


def world2(rho, n, T, gen, b=0.2, a=0.4, c=0.4):
    x = torch.randint(0, 2, (n, T), generator=gen, device=DEV).float() * 2 - 1
    y = torch.empty(n, T, device=DEV)
    th = torch.rand(n, 2, generator=gen, device=DEV) * 2 - 1
    for t in range(T):
        real = torch.rand(n, 2, generator=gen, device=DEV) < rho
        seen = torch.where(real, th, torch.rand(n, 2, generator=gen, device=DEV) * 2 - 1)
        y[:, t] = b * x[:, t] + a * seen[:, 0] + c * x[:, t] * seen[:, 1]
        sw = torch.rand(n, 2, generator=gen, device=DEV) < 1 / 8
        th = torch.where(sw, torch.rand(n, 2, generator=gen, device=DEV) * 2 - 1, th)
    return x, y


def ladder(x, y, coef):
    """Losses of the reference predictors. coef: the fixed one-lag coefficient shared by both reliabilities."""
    r = y - 0.2 * x
    rp = torch.cat([torch.zeros_like(r[:, :1]), r[:, :-1]], 1)                       # previous residual
    xp = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
    yp = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
    z = (1 + x * xp) * rp
    num = torch.cumsum(z * r, 1) - z * r                                               # sums over the past only
    den = torch.cumsum(z * z, 1) - z * z
    out = {"always zero": y, "sense only (0.2 x)": r, "sense + previous y": r - coef["y"] * yp,
           "sense + previous residual": r - coef["r"] * rp, "sense + both cues (fixed)": r - coef["z"] * z,
           "sense + both cues, coefficient learned in life": r - num / (1 + den) * z}
    return {k: float((v ** 2).mean()) for k, v in out.items()}


def best_coef(streams):
    """One coefficient per cue for both reliabilities together (least squares on the pooled data)."""
    tot = {k: [0.0, 0.0] for k in "yrz"}
    for x, y in streams:
        r = y - 0.2 * x
        rp = torch.cat([torch.zeros_like(r[:, :1]), r[:, :-1]], 1)
        xp = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], 1)
        yp = torch.cat([torch.zeros_like(y[:, :1]), y[:, :-1]], 1)
        for k, cue in (("y", yp), ("r", rp), ("z", (1 + x * xp) * rp)):
            tot[k][0] += float((cue * r).sum()); tot[k][1] += float((cue * cue).sum())
    return {k: v[0] / v[1] for k, v in tot.items()}


def sensor_genome():
    """Two lines: cell 0 -> 1 when x = +1, cell 1 -> 0 when x = -1, both at full strength; read +0.8 / -0.8 on them.
    The two cells hold 2/8 of the matter at birth, so the reading is 0.2 x. Nothing touches y."""
    word = lambda src, dst, contact, comp, k: src | dst << 3 | contact << 6 | comp << 10 | k << 11
    words = [word(0, 1, 8, 0, 32768), word(1, 0, 8, 1, 32768)] + [0] * 22
    read = [-26214, 26214] + [0] * 6
    raw = struct.pack("<24I", *words) + struct.pack("<8h", *read) + struct.pack("<I", 2) + bytes(12)
    assert len(raw) == 128
    return raw.hex()


if __name__ == "__main__":
    gen = torch.Generator(device=DEV).manual_seed(6)
    n, T = 8192, 1024
    S = {rho: world2(rho, n, T, gen) for rho in (0.2, 0.8)}
    coef = best_coef(S.values())
    print("fixed coefficients shared by both reliabilities:", {k: round(v, 4) for k, v in coef.items()})
    L = {rho: ladder(*S[rho], coef) for rho in S}
    print("| predictor | rho 0.2 | rho 0.8 | mean |")
    for k in L[0.2]:
        print(f"| {k} | {L[0.2][k]:.5f} | {L[0.8][k]:.5f} | {(L[0.2][k] + L[0.8][k]) / 2:.5f} |")
    hx = sensor_genome()
    g = tuple(a[0] for a in J.decode([hx]))
    q0 = torch.full((n, J.CELLS), 1 / J.CELLS, device=DEV)
    e = [float(J.live(g, *S[rho], q0)[1].mean()) for rho in S]
    print(f"hand-wired sensor in the grammar (2 lines): rho 0.2 {e[0]:.5f}, rho 0.8 {e[1]:.5f}, mean {(e[0] + e[1]) / 2:.5f}")
    print("genome hex:", hx)
    for k_ in (2048, 8192):                                   # the same wiring at weaker strengths: does a weak version already pay?
        raw = bytearray(bytes.fromhex(hx))
        for i in (0, 1):
            w = struct.unpack_from("<I", raw, 4 * i)[0]
            struct.pack_into("<I", raw, 4 * i, (w & 0x7FF) | k_ << 11)
        g = tuple(a[0] for a in J.decode([bytes(raw).hex()]))
        e = [float(J.live(g, *S[rho], q0)[1].mean()) for rho in S]
        print(f"same wiring at strength {k_}/32768: mean {(e[0] + e[1]) / 2:.5f}")
    raw = bytearray(bytes.fromhex(hx)); struct.pack_into("<I", raw, 4, 0); struct.pack_into("<I", raw, 112, 1)
    g = tuple(a[0] for a in J.decode([bytes(raw).hex()]))
    e = [float(J.live(g, *S[rho], q0)[1].mean()) for rho in S]
    print(f"only the first of the two lines: mean {(e[0] + e[1]) / 2:.5f}")
