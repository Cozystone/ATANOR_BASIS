"""E5: sealed readout of the first evolution run, by the rules fixed in E1 section 9.

    python E5-judge.py <representatives.json> <file holding the sealed string>

Independent executor (torch), not the evolution engine. Genomes are decoded from the 128-byte format of the handoff.
For every representative and every condition: 4096 independent streams. Three copies share the same 512 test
observations: lived (1024 observations of the same condition first), shuffled (the same 1024 with y permuted in time),
newborn (no past). Loss = mean squared error against y, over all 512 and over the first 64.
"""

import hashlib
import json
import sys
import numpy as np
import torch

DEV, CELLS, LINES, STREAMS, PAST, TEST = "cuda", 8, 24, 4096, 1024, 512
BUNDLES = {
    "evo": [("tied", 1 / 8, 0.2), ("tied", 1 / 8, 0.8)],
    "B": [("tied", 1 / 8, 0.1), ("tied", 1 / 8, 0.5), ("tied", 1 / 8, 0.9)],
    "D1": [("tied", 1 / 32, float(np.sqrt(0.315 / (31 / 32)))), ("tied", 1 / 8, 0.6), ("tied", 1 / 2, float(np.sqrt(0.315 / 0.5)))],
    "D2": [("split", 1 / 8, 0.5), ("split", 1 / 8, 0.8)],
    "reversal": [("tied", 1 / 8, 0.2, 0.8), ("tied", 1 / 8, 0.8, 0.2)],      # past at the first reliability, test at the second
}
LINE = {"B": 0.2728, "D1": 0.2826, "D2": 0.2923}


def decode(hexes):
    raw = np.array([np.frombuffer(bytes.fromhex(h), np.uint8) for h in hexes])
    w = raw[:, :96].copy().view("<u4").astype(np.int64)
    t = lambda a: torch.tensor(a, device=DEV)
    b = raw[:, 96:112].copy().view("<i2").astype(np.float32) / 32767
    return (t(w & 7), t((w >> 3) & 7), t((w >> 6) & 15), t(((w >> 10) & 1).astype(bool)),
            t((((w >> 11) & 0xFFFF) / 32768).astype(np.float32)), t(b))


def stream(kind, h, rho, n, T, gen, theta=None):
    x = torch.randint(0, 2, (n, T), generator=gen, device=DEV).float() * 2 - 1
    y = torch.empty(n, T, device=DEV)
    th = torch.rand(n, 2, generator=gen, device=DEV) * 2 - 1 if theta is None else theta
    for t in range(T):
        law = th[:, 0] * x[:, t] if kind == "tied" else torch.where(x[:, t] > 0, th[:, 0], th[:, 1])
        real = torch.rand(n, generator=gen, device=DEV) < rho
        y[:, t] = torch.where(real, law, torch.rand(n, generator=gen, device=DEV) * 2 - 1)
        sw = torch.rand(n, 2, generator=gen, device=DEV) < h
        th = torch.where(sw, torch.rand(n, 2, generator=gen, device=DEV) * 2 - 1, th)
    return x, y


def live(g, x, y, q):
    """One genome, many streams. Returns the final state and the squared error of every observation."""
    src, dst, contact, comp, k, b = (a.unsqueeze(0).expand(len(x), -1) for a in g)
    err = torch.empty_like(y)
    one = torch.ones(len(x), 1, device=DEV)
    opened = (contact != CELLS + 1, contact != CELLS)
    for t in range(x.shape[1]):
        xs, ys = x[:, t:t + 1], y[:, t:t + 1]
        for phase in (0, 1):
            g_ = torch.cat([q, (1 + xs) / 2, (1 + ys) / 2, one], 1).gather(1, contact)
            f = k * q.gather(1, src) * torch.where(comp, 1 - g_, g_) * opened[phase]
            q = q.scatter_add(1, src, -f).scatter_add(1, dst, f)
            if phase == 0:
                err[:, t] = ((q * b).sum(1) - ys[:, 0]) ** 2
    return q, err


if __name__ == "__main__":
    reps = json.load(open(sys.argv[1]))
    secret = open(sys.argv[2]).read().strip()
    print("sealed string sha256", hashlib.sha256(secret.encode()).hexdigest())
    R = reps["representatives"]
    cat = b"".join(bytes.fromhex(r["hex"]) for r in R)
    assert all(hashlib.sha256(bytes.fromhex(r["hex"])).hexdigest() == r["sha256"] for r in R)
    print("representatives sha256", hashlib.sha256(cat).hexdigest(), "matches" if hashlib.sha256(cat).hexdigest() == reps["sha256_concatenated"] else "DIFFERS")
    G = decode([r["hex"] for r in R])
    rows = []
    for i, r in enumerate(R):
        g = tuple(a[i] for a in G)
        row = dict(group=r["group"], generation=r["generation"], id=r["id"], lines=int((g[4] > 0).sum()),
                   sees_y=bool(((g[2] == CELLS + 1) & (g[4] > 0)).any()), sees_x=bool(((g[2] == CELLS) & (g[4] > 0)).any()), cells={})
        for bundle, conds in BUNDLES.items():
            for ci, cond in enumerate(conds):
                seed = int.from_bytes(hashlib.sha256(f"{secret}:{bundle}:{ci}:{r['group']}".encode()).digest()[:8], "little") >> 1
                gen = torch.Generator(device=DEV).manual_seed(seed)
                kind, h, rho = cond[:3]
                q0 = torch.full((STREAMS, CELLS), 1 / CELLS, device=DEV)
                xp, yp = stream(kind, h, rho, STREAMS, PAST, gen)
                xt, yt = stream(kind, h, cond[3] if len(cond) > 3 else rho, STREAMS, TEST, gen)
                perm = torch.argsort(torch.rand(STREAMS, PAST, generator=gen, device=DEV), 1)
                out = {"zero": [float((yt ** 2).mean()), float((yt[:, :64] ** 2).mean())]}
                for name, q in (("lived", live(g, xp, yp, q0)[0]), ("shuffled", live(g, xp, yp.gather(1, perm), q0)[0]), ("newborn", q0)):
                    e = live(g, xt, yt, q)[1]
                    out[name] = [float(e.mean()), float(e[:, :64].mean())]
                row["cells"][f"{bundle}:{ci}"] = out
        rows.append(row)
        print(r["group"], r["generation"], "lines", row["lines"], "sees y", row["sees_y"],
              {b: round(float(np.mean([v["lived"][0] for k, v in row["cells"].items() if k.startswith(b + ":")])), 4) for b in BUNDLES}, flush=True)
    json.dump(rows, open(__file__.replace("E5-judge.py", "E5-readout.json"), "w"), indent=1)
    mean = lambda row, b, who, j: float(np.mean([v[who][j] for k, v in row["cells"].items() if k.startswith(b + ":")]))
    print("| lineage | generation | lines | sees y | " + " | ".join(f"{b} lived / newborn / shuffled / zero" for b in ("evo", "B", "D1", "D2")) + " | level |")
    passed = {1: 0, 2: 0, 3: 0}
    for row in rows:
        lv = 0
        if row["generation"] > 0:
            l1 = mean(row, "evo", "newborn", 0) < mean(row, "evo", "zero", 0)
            ok = lambda b: (mean(row, b, "lived", 0) <= LINE[b] and mean(row, b, "lived", 1) < mean(row, b, "newborn", 1)
                            and mean(row, b, "lived", 1) < mean(row, b, "shuffled", 1) and not mean(row, b, "newborn", 0) <= LINE[b])
            l2, l3 = ok("B"), ok("D1") and ok("D2")
            lv = 3 if (l1 and l3) else 2 if (l1 and l2) else 1 if l1 else 0
            for n, flag in ((1, l1), (2, l1 and l2), (3, l1 and l3)):
                passed[n] += flag
        print(f"| {row['group']} | {row['generation']} | {row['lines']} | {row['sees_y']} | " + " | ".join(
            " / ".join(f"{mean(row, b, w, 0):.4f}" for w in ("lived", "newborn", "shuffled", "zero")) for b in ("evo", "B", "D1", "D2")) + f" | {lv if row['generation'] else '-'} |")
    print("lineages meeting each level (of 12, 10 needed):", passed)
