"""One being alone in a new room: it lives a few lives, sleeps (learns from only those), and goes on. How many lives of its own until it knows the room?  (12-24, the price of learning in few lives)
LIVES=lives between two nights, LR=step      python alone.py ROOM CAP COPIES BRAIN...      each copy of a brain is a being of its own with its own luck; nothing is shared"""
import os, sys, time
import torch, flock as F, infant2 as I
from trough import life
room, cap, C, B = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; n = F.B; DEV = F.DEV; TOP = float(os.environ.get('NEED', .65)); EP, PT = int(os.environ.get('EP', 4)), int(os.environ.get('PT', 4))
sd = [torch.load(f, weights_only=True, map_location=DEV) for f in B for _ in range(C)]; p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; M = len(sd); opt = F.Adam(p); g = torch.Generator(device=DEV).manual_seed(int(os.environ.get('SEED', 1)))
def read():
    if room == 'J': return [life({k: v[m:m + 1].cpu() for k, v in p.items()}, False, 400)[1] for m in range(M)]
    I.Base.floor = .2; Z = F.live('corr', p, [{room: 400}] * M, torch.Generator(device=DEV).manual_seed(880000), True); I.Base.floor = 0.; return Z[9][:, 24:].float().mean((1, 2)).tolist()
OLD, ONLY = os.environ.get('OLD', 'ADGHNP'), [x for x in os.environ.get('ONLY', '').split(',') if x]      # OLD: rooms it knew; ONLY=parts of the brain allowed to change (names begin with), empty = all
def kept():      # right acts in the rooms it knew, a mean over rooms
    I.Base.floor = .2; Z = F.live('corr', p, [{k: 400 for k in OLD}] * M, torch.Generator(device=DEV).manual_seed(880000), True); I.Base.floor = 0.
    a, ok, pr = Z[4], Z[9].float(), Z[10].float(); f = lambda x: x.view(M, F.L, len(OLD), 400).sum((1, 3)); return (f(ok * pr) / f(pr).clamp(min=1)).mean(1).tolist()
if ONLY:
    step = opt.step
    opt.step = lambda p, g, **k: step(p, {q: (v if any(q.startswith(o) for o in ONLY) else None) for q, v in g.items()}, **k)
with torch.no_grad(): O0 = kept()
marks = [x for x in (0, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 20480) if x <= cap]; seen, R, t0 = 0, [], time.time(); one = torch.ones(M, device=DEV)
with torch.no_grad(): R.append((0, read()))
while seen < cap:
    F.learn('corr', p, opt, F.live('corr', p, [{room: n}] * M, g, harm=one, act=True), g, epochs=EP, parts=PT); old, seen = seen, seen + n
    if any(old < x <= seen for x in marks):
        with torch.no_grad(): R.append((seen, read()))
with torch.no_grad(): O1 = kept()
def first(m):
    v = [(s, r[m]) for s, r in R]; return next((v[i][0] for i in range(len(v) - 1) if v[i][1] >= TOP and v[i + 1][1] >= TOP), None)
print(f'room {room} lives a night {n} step {F.LR} epochs {EP} parts {PT} only {','.join(ONLY) or 'all'} | {time.time() - t0:.0f} s')
for m in range(M): print(f"  {os.path.basename(B[m // C])[3:-3]:32s} #{m % C} known after {first(m)} old rooms {O0[m]:.2f}>{O1[m]:.2f} | " + ' '.join(f'{s}:{r[m]:.2f}' for s, r in R), flush=True)
