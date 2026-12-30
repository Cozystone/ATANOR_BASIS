"""Is the way of THIS house written in her memory at all? (12-30 10:45, seat na.)   Newborn hands gain nothing from what a house has shown them (use of the house 0).  Two very different reasons: nothing is written, or it is written and the hand does not ask for it.  The first needs another memory, the second only learning.
   Open houses only (n1 named, p3 pushed, q8 left in peace), the law stays ; whenever a glass falls (her belly set to one half, nothing tried yet) an outsider reads from ONE part of what she holds in mind which law this house has: a line drawn through one half of the lives, tried on the other half, both ways round, 1/3 = nothing is there.
   This is OUR reading for finding out.  It is no part of her and gives her nothing.      python law_read.py BRAIN[,BRAIN..] LIVES(a law) STAY SEED"""
import os, sys, time; AV = sys.argv[1:]; BR, N1, STAY, SEED = AV[0].split(','), *(int(x) for x in AV[1:4]); S_ = 'WORK/'; src = open(S_ + 'na_check/walk_homes.py', encoding='utf-8').read(); N = N1 * 3
os.environ.setdefault('MOVE', 'HOUSES=n1/o1,p3/o1,q8/o1'); a, b = src.index("import os, sys, time; AV"), src.index("w = enter(torch.zeros(T"); sys.argv = ['x', AV[0], str(N), '1', str(STAY), str(SEED)]; exec(src[a:b])      # the same walk, up to the door
AT = (1, 2, 4, 8, 16, 24); n1_ = ix % n < N; law = (ix % N) % len(HS); PARTS = {'the core': [0], 'the two old sheets': [1], 'last scene, where acts led': [2, 3], 'the sixteen sheets': [4], 'the rest': None, 'all of it': None}
w = enter(torch.zeros(T, dtype=torch.long, device=DEV), False)
for _ in range(int(os.environ.get('WARM', 400))): me.look([(ix, w)])
store = w.store.float(); w = enter(law.clone()); w.dealt[:] = False; flat = lambda: {k: torch.cat([me.st[j].reshape(T, -1).float() for j in (js if js is not None else range(5, len(me.st)) if k == 'the rest' else range(len(me.st)))], 1) for k, js in PARTS.items()}; KEEP = {}; have = torch.zeros(T, len(AT), dtype=torch.bool, device=DEV); acts = torch.zeros(T, len(AT), 4, device=DEV)
for t in range(STAY):
    b0 = w.shuts.clone(); L = me.look([(ix, w)]); f_ = None
    for m, c in enumerate(AT):
        now = (w.shuts == c) & (b0 < c)
        if now.any():
            f_ = f_ or flat()
            for k, x in f_.items(): z = KEEP.setdefault((k, m), torch.zeros(T, x.shape[1], device=DEV)); z[now] = x[now]
            have[now, m] = True
    if t % 128 == 0: print(f"{time.strftime('%T')} look {t} of {STAY}, {time.time() - t0:.0f} s, glasses {w.shuts.float().mean():.1f}", file=sys.stderr, flush=True)
def told(x, y):      # x lives numbers, y which law ; half learns, the other half is asked, both ways round
    x = x - x.mean(0); x = x / x.std(0).clamp(min=1e-6); k = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)).to(x.device); r = []; Y = torch.eye(len(HS), device=x.device)[y].double() - 1 / len(HS)
    for t_, v_ in ((k[::2], k[1::2]), (k[1::2], k[::2])): Kt = (x[t_] @ x[t_].T / x.shape[1]).double(); q = torch.linalg.solve(Kt + .3 * torch.eye(len(t_), device=x.device, dtype=Kt.dtype), Y[t_]); r.append(((x[v_] @ (x[t_].T @ q.float())).argmax(1) == y[v_]).double().mean())
    return float(sum(r) / 2)
print(f"{time.strftime('%F %T')} | {n} lives a brain, {n // 3} a law, laws {','.join(HS)}, {STAY} looks | right share, 1/3 is nothing (+-{(2 / 9 / n) ** .5:.2f}) | read when the glass number .. falls, that is after one glass less | {time.time() - t0:.0f} s")
for m_, br in enumerate(BR):
    me_ = ix // n == m_; ok = [have[:, c] & me_ for c in range(len(AT))]; print(f"{br} | glass number " + ' '.join(f'{c:6d}' for c in AT) + '   lives: ' + ' '.join(str(int(o.sum())) for o in ok))
    for k in PARTS: print(f'   {k:28s} ' + ' '.join(f'{told(KEEP[k, c][ok[c]], law[ok[c]]):6.2f}' if (k, c) in KEEP and int(ok[c].sum()) > 60 else '     -' for c in range(len(AT))), flush=True)
