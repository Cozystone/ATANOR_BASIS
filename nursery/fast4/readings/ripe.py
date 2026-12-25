"""room N taken apart: for each ripening time, how often the infant's first reach after a meal comes too early, on the second, or late; and by which meal of the life.   python tmp/ripe.py fastV N SEED U BIRTH:GIFTS .."""
import sys; V, n, seed, U = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; F_ = [a.split(':') for a in sys.argv[5:]]; sys.argv = sys.argv[:1]; sys.path.insert(0, V)
import torch, engine as E, glob
from engine import *
TIMING = 256
files = [glob.glob(f'out/snap/*_ADGHKNPR_{b}_u{U}.pt')[0] for b, _ in F_]; th = load(files); opts = torch.tensor([int(o) for _, o in F_], dtype=torch.int32, device=DEV); M = len(th); kd = rooms([{'N': n}] * M)
_, _, ph, W_, _, mk, _, _, _, _ = live(th, kd, seed, HID | GREEDY | RECORD | TIMING, floor=.2, opts=opts, gap=1., span=64., T=64); W_ = W_.long(); al = (mk & 1) > 0; tc = (W_ & 1 > 0) & al; T = ph.shape[1]
d = ph[:, 1:] - ph[:, :-1]; good = (d > 0) & (d < .5); tau = torch.where(good, 1 / d.clamp(min=1e-6), torch.full_like(d, float('nan'))).nanmedian(1).values      # M n
for m in range(M):
    row = []
    for ta in (5, 8, 11, 14, 17):
        on = (tau[m] - ta).abs() < .3; early = right = late = tot = 0; byk = {}
        P = (ph[m][:, on] * ta).cpu(); C = tc[m][:, on].cpu(); A_ = al[m][:, on].cpu()
        for j in range(min(P.shape[1], 220)):
            first = None; k = 0
            for t in range(P.shape[0]):
                if not A_[t, j]: break
                if C[t, j]:
                    s = float(P[t, j]); first = s if first is None else first
                    if s >= ta - 1e-3:      # eaten
                        if t >= 24: q = first - ta; tot += 1; early += q < -.5; right += -.5 <= q < .5; late += q >= .5; byk.setdefault(k, []).append(q)
                        first = None; k += 1
        row.append(f'{ta}: {early / max(tot, 1):.2f} {right / max(tot, 1):.2f} {late / max(tot, 1):.2f} (first reach {sum(sum(v) for v in byk.values()) / max(tot, 1):+.1f} s)')
    print(F_[m][0], F_[m][1], '| early right late | ' + ' | '.join(row), flush=True)
