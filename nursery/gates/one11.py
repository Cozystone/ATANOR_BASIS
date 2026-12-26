"""gate 11 for a brain of the main line (12-26): one life that is never cut.  Each day another room with other things in it (kinds in turn), DAYS days of BT looks, no weight changes, the sheets keep their size.
Then every room again in drawn order, STAY looks each, with rooms never seen (one more of each kind) in between.  Right = the best act there is at that look.  A room stays as it was left.
python gates/one11.py N SHEET GIFTS KINDS DAYS BT FILE..     env FLOOR=.2|0  WIPE=1 (what was kept is made blank before the return, the thinking core goes on)"""
import os, sys; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = sys.argv[:1] + ['-']
import torch, anyroom as Y, infant2 as I
J, DEV, K, A = Y.J, Y.DEV, I.K, I.A; n, sheet, op, kinds, days, BT, files = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3], int(ARG[4]), int(ARG[5]), ARG[6:]; STAY = 16; FL = float(os.environ.get('FLOOR', .2)); f = lambda x: ' '.join('%.3f' % float(v) for v in x)
@torch.no_grad()
def life(p, wipe=False, seed=sheet):
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); kn = [kinds[d % len(kinds)] for d in range(days)] + list(kinds); ws = [I.WORLDS[k](N, g, True) for k in kn]
    for w in ws[1:]:
        if hasattr(w, 'wire') and hasattr(ws[0], 'wire'): w.wire = ws[0].wire
    for w in ws:
        w.floor = FL; w.drain = .05
        if hasattr(w, 'know') and w.know.dim() == 2: w.know[:] = 1.
    order = torch.randperm(len(ws), generator=torch.Generator().manual_seed(seed)).tolist(); plan = [(d, t) for d in range(days) for t in range(BT)] + [(r, 1000 + t) for r in order for t in range(STAY)]
    st = J.fresh(M, n, opts=op); blank = J.fresh(M, n, opts=op); felt = torch.zeros(N, 17, device=DEV); V = lambda x: x.view(M, n, *x.shape[1:]).float(); store, alive = ws[0].store, ws[0].alive; back = {r: torch.zeros(STAY, M, device=DEV) for r in order}; end = torch.zeros(days, M, device=DEV); first = torch.zeros(days, M, device=DEV); live_ = []
    for r, t in plan:
        w = ws[r]; w.store, w.alive = store, alive
        if hasattr(J, 'night') and t in (0, 1000): st = J.night(st)      # with notebooks (fast9/books.py): a night lies before every room, on the days and on the way back
        if wipe and (r, t) == (order[0], 1000): st = tuple(x if j == 0 else y for j, (x, y) in enumerate(zip(st, blank)))
        w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, op); a = lg.reshape(N, A).argmax(1); rw, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, w.savour if op & J.TASTE else rw, al); store, alive = w.store, w.alive
        z = V(ok & (al > 0)).mean(1)
        if t >= 1000: back[r][t - 1000] = z
        else:
            if t >= BT - min(64, BT // 2): end[r] += z / min(64, BT // 2)
            if t < 24: first[r] += z / 24
        if t == BT - 1: live_.append(V(alive).mean(1))
    return kn, back, first, end, torch.stack(live_)
if __name__ == '__main__':
    p = J.load(files); R = {}
    for nm in ('whole', 'blank'):
        Q = [life(p, nm == 'blank', sheet + q) for q in range(int(os.environ.get('ORDERS', 1)))]; kn = Q[0][0]; b = {r: torch.stack([q[1][r] for q in Q]).mean(0) for r in Q[0][1]}; fi, en, al = [torch.stack([q[j] for q in Q]).mean(0) for j in (2, 3, 4)]      # ORDERS: so many sheets, each with its own order of going back (12-27)
         old = range(days // 2); m = lambda rs, a, c: torch.stack([b[r][a:c].mean(0) for r in rs]).mean(0); nev = range(days, len(kn)); R[nm] = m(range(days), 0, 8) - m(nev, 0, 8); R[nm + 'old'] = m(old, 0, 8) - m(nev, 0, 8); R[nm + 'late'] = en[days // 2:].mean(0) - en[:days // 2].mean(0)
        print(f'{nm:5s} {days} days of {BT} looks | back, looks 1-8: all {f(m(range(days), 0, 8))} | older half {f(m(old, 0, 8))} | never seen {f(m(nev, 0, 8))} | looks 9-16 {f(m(range(days), 8, 16))} never {f(m(nev, 8, 16))}\n      end of a day, first half {f(en[:days // 2].mean(0))} second {f(en[days // 2:].mean(0))} | alive at the end {f(al[-1])}')
        for k in kinds: print('      ', k, 'back', f(m([r for r in range(days) if kn[r] == k], 0, 8)), '| never', f(m([r for r in nev if kn[r] == k], 0, 8)), '| end of its days', f(torch.stack([en[r] for r in range(days) if kn[r] == k]).mean(0)))
    if days >= 12: ok = [R['whole'] >= .15, R['wholeold'] >= .15, R['wholelate'] >= -.03, R['blank'] < R['whole'] / 2]; print('lead of the older half', f(R['wholeold']), '| skill of later days less that of the first', f(R['wholelate'])); print('GATE 11 lines by birth', torch.stack(ok).tolist(), 'first three', 'PASS' if torch.stack(ok)[:, :3].all() else 'NOT')
    print('lead', f(R['whole']), '| with the sheets blank', f(R['blank']))
