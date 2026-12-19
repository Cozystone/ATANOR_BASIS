"""Evaluator side: a larger bank of forked decision moments (same procedure as forks.run), saved to a folder of its own.

    python tools/body20/ceiling_bank.py <first seed> <batches> <output folder>
"""
import sys
from pathlib import Path
from forks import *

if __name__ == '__main__':
    start, batches, out = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    net = next(models())[2]
    n, total = 384, 0
    with torch.no_grad():
        for j in range(batches):
            T = [90, 120, 155, 180][j % 4]
            W.L = T + 20
            v = []
            for k in range(5):
                w = World(n, start + j)
                trace = []
                def act(t, lg, x, h):
                    if not k and t == T:
                        trace.append(torch.cat([x, lg, h], 1)); trace.append(w.alive.clone())
                    return torch.full_like(lg[:, 0], k, dtype=torch.long) if T <= t < T + 5 else lg.argmax(1)
                changes = []
                def beat(b):
                    if b.t >= T: changes.append(b.r)
                M.roll(net, w, act=act, beat=beat)
                w.pool.shutdown()
                if not k: live = trace.pop(); now = trace.pop()
                v.append(torch.where(w.alive, sum(changes), -2.))
            v = torch.stack(v, 1)
            m = live & (v.std(1) > 1e-4)
            torch.save((now[m].cpu(), v[m].cpu()), out / f'{j}.pt')
            total += int(m.sum())
            print(j, total, metrics(v[m], now[m, 497:502].argmax(1)).mean(0).tolist(), flush=True)
