"""break_table.py (ga, 12-30 09:25, asked by seat maker): is the one line without a brain only weak because it lies still when full and because its line is a poor one?   Read off join_body_g5_41.npz, nothing run anew.
   A  what a stretch of the arm brought, by how full: the same fulness, brain / one line / lot
   B  the SAME looks, the brain's own lives: which thing the brain goes for, and which thing four notes would have gone for there, with the same eye (8 numbers of a look) and the same touches behind them:  right = it is the one that feeds
        note 1  his line: most like what fed last ; when that failed another by lot
        note 2  keeps the last touches (look, what it brought) ; each thing in view is worth what the touch most like it brought, if like enough ; never touched: .4 ; the best of them
        note 3  as 2, but things that gave nothing since the last meal are out, and when all are out it begins anew
        count   the true names instead of looks (no eye can do better with this rule)
   python break_table.py FILE"""
import sys, numpy as np; sys.stdout.reconfigure(encoding='utf-8'); d = dict(np.load(sys.argv[1])); way, ways, n = d['way'], [str(x) for x in d['ways']], int(d['n']); T, N = d['ask'].shape; b_ = np.arange(N) // n; rs = np.random.RandomState(0); t_, i_ = np.arange(T)[:, None], np.arange(N)[None]
food = (d['role'] == 0).argmax(2); act, hit, got, st = d['act'], d['hit'], d['got'], d['store']; before = np.concatenate([np.full((1, N), .5), st[:-1]]); lk = d['look'].astype(np.float32); there = np.abs(lk).sum(3) > 0; sm = lk / np.maximum(np.linalg.norm(lk, axis=3, keepdims=True), 1e-6); nb = d['nb']; near = np.where(np.arange(3)[None, None] < nb[:, :, None], d['near'], -2); reach = act < 3; quiet = ~d['now']
print('A  what a stretch brought (1 fed), by how full before it: share of its looks, stretches, brought')
for w, k in enumerate(ways):
    if k in ('whole, any', 'whole, two in three', 'no ear, any', 'NO BRAIN, any', 'ONE LINE, any', 'ONE LINE, two in three'):
        z = (way == w)[None] & quiet; print(f'   {k:26s} | ' + ' | '.join(f"{lo:.1f}-{hi:.1f}: {(z & (before >= lo) & (before < hi)).sum() / z.sum():.2f} {reach[z & (before >= lo) & (before < hi)].mean():.2f} {got[z & reach & (before >= lo) & (before < hi)].mean():.2f}" for lo, hi in ((0, .35), (.35, .5), (.5, .7), (.7, .85), (.85, 1.1))))
def notes(i):      # one life: for every look, the thing each note would go for (as the eye names it) before the look's touch is known
    out = np.full((T, 4), -9); last = np.zeros(8); mem = []; bad = []; val = {}; out_ = set()
    for t in range(T):
        if t % 64 == 0: mem, bad, val, out_ = [], [], {}, set()
        ok = np.where(there[t, i] & (near[t, i] >= 0))[0]
        if len(ok):
            wants = ok[(sm[t, i, ok] @ last).argmax()]; out[t, 0] = near[t, i, wants]
            def worth(p):
                if not mem: return .4 + rs.rand() * .01
                s = [float(sm[t, i, p] @ l) for l, _ in mem]; j = int(np.argmax(s)); return (mem[j][1] if s[j] > .8 else .4) + rs.rand() * .01
            v = {p: worth(p) for p in ok}; out[t, 1] = near[t, i, max(v, key=v.get)]
            isbad = {p: any(float(sm[t, i, p] @ l) > .8 for l in bad) for p in ok}; v3 = {p: (v[p] if not isbad[p] else -5 + rs.rand()) for p in ok}; out[t, 2] = near[t, i, max(v3, key=v3.get)]
            vt = {p: (val.get(near[t, i, p], .4) if near[t, i, p] not in out_ else -5) + rs.rand() * .01 for p in ok}; out[t, 3] = near[t, i, max(vt, key=vt.get)]
        h, g = hit[t, i], got[t, i]      # now what truly happened to this body: it touched thing h, which brought g
        e = d['e'][t, i]
        if e < 3 and there[t, i, e]:
            l = sm[t, i, e]
            if g > 0: last = l; bad = []; out_ = set()
            else:
                if len(ok) and e == ok[(sm[t, i, ok] @ last).argmax()] and len(ok) > 1: last = sm[t, i, rs.choice([p for p in ok if p != e])]
                bad.append(l); out_.add(h)
                if len(out_) >= 3: out_ = {h}; bad = [l]
            mem = [(a, b) for a, b in mem if float(a @ l) < .8] + [(l, float(g))]; mem = mem[-3:]; val[h] = float(g)
    return out
print('\nB  the same looks (no call, from the ninth look at a table): goes for the thing that feeds'); names = np.concatenate([near, np.full((T, N, 1), -3)], 2)[t_, i_, act]; late = (np.arange(T) % 64 >= 8)[:, None]; NT = np.stack([notes(i) for i in range(N)], 1); seen = (near == food[:, :, None]).any(2)
for w, k in enumerate(ways):
    z = (way == w)[None] & quiet & late & reach & seen; f = lambda y, m: ' '.join([f'{(y == food)[m].mean():.2f}'] + [f'{(y == food)[m & (b_ == b)[None]].mean():.2f}' for b in range(4)]); print(f'   {k:28s} {int(z.sum()):5d} looks | who lived it {f(names, z)} | note 1 {f(NT[:, :, 0], z)} | note 2 {f(NT[:, :, 1], z)} | note 3 {f(NT[:, :, 2], z)} | count {f(NT[:, :, 3], z)}')
print('\n   hungry only (belly under .5 before the look)')
for w, k in enumerate(ways):
    z = (way == w)[None] & quiet & late & reach & seen & (before < .5); f = lambda y, m: f'{(y == food)[m].mean():.2f}'; print(f'   {k:28s} {int(z.sum()):5d} looks | who lived it {f(names, z)} | note 1 {f(NT[:, :, 0], z)} | note 2 {f(NT[:, :, 1], z)} | note 3 {f(NT[:, :, 2], z)} | count {f(NT[:, :, 3], z)}')
print('\nC  life by life (each life one number), whole less twin: mean, sure to'); W = {k: way == i for i, k in enumerate(ways)}
def per(y, m): return np.array([y[:, i][m[:, i]].mean() if m[:, i].any() else np.nan for i in range(N)])
for nm, a, b, m in (('always right less no ear, at a call', 'whole, always right', 'no ear, any', d['ask']), ('names any less no ear, at a call', 'whole, any', 'no ear, any', d['ask']), ('names any less no ear, all looks', 'whole, any', 'no ear, any', np.ones((T, N), bool)), ('two in three less no ear, at a call', 'whole, two in three', 'no ear, any', d['ask']), ('never right less no ear, at a call', 'whole, never right', 'no ear, any', d['ask'])):
    p = per(got, m); df = np.array([np.nanmean(p[W[a] & (b_ == q)]) - np.nanmean(p[W[b] & (b_ == q)]) for q in range(4)]); se = np.sqrt(sum(np.nanvar(p[W[a] & (b_ == q)], ddof=1) / np.sum(~np.isnan(p[W[a] & (b_ == q)])) + np.nanvar(p[W[b] & (b_ == q)], ddof=1) / np.sum(~np.isnan(p[W[b] & (b_ == q)])) for q in range(4))) / 4; print(f'   {nm:38s} {df.mean():+.3f} (sure to {se:.3f}) by birth {" ".join("%+.2f" % x for x in df)}')
print('\nD  moment by moment (what it had touched since its last meal at this table; no call at this look): where it reaches.   fed at its last touch: to the same thing | one has failed since: again to the failed, to the one that fed, to the third | two have failed: to the one left')
for w, k in enumerate(ways):
    C = np.zeros((3, 4))
    for i in np.where(way == w)[0]:
        fed, failed = -1, []
        for t in range(T):
            if t % 64 == 0: fed, failed = -1, []
            if fed >= 0 and quiet[t, i] and act[t, i] < 3 and all(q in near[t, i] for q in range(3)):
                x = near[t, i, act[t, i]]; f_ = [q for q in failed if q != fed]; m = 0 if not failed else 1 if len(failed) == 1 else 2 if len(failed) == 2 else -1
                if m == 0: C[0] += [1, x == fed, 0, 0]
                elif m == 1 and failed[0] == fed: C[1] += [1, x == fed, 0, x != fed]
                elif m == 2: C[2] += [1, x not in failed, x == failed[-1], x == failed[0]]
            h = hit[t, i]
            if h >= 0:
                if got[t, i] > 0: fed, failed = h, []
                elif h not in failed: failed = failed + [h] if len(failed) < 3 else [h]
                else: failed = [q for q in failed if q != h] + [h]
    print(f"   {k:28s} fed last ({C[0, 0]:.0f}): same {C[0, 1] / max(C[0, 0], 1):.2f} | the one that fed has just failed ({C[1, 0]:.0f}): again to it {C[1, 1] / max(C[1, 0], 1):.2f} | two failed ({C[2, 0]:.0f}): to the one left {C[2, 1] / max(C[2, 0], 1):.2f}, to the last failed {C[2, 2] / max(C[2, 0], 1):.2f}")
