"""several copies of one child each live another day; in the evening what each laid down is simply added, and all wake with the sum (12-30 00:50).
gate 11's rooms and way of going back.  ARMS=<one arm> COPIES=2 SHARE=1|0 python night/many.py LIVES SHEET ORDERS PATTERN
day d is lived by copy d % COPIES; after every COPIES days a night for all.  Then the FIRST copy goes back to every room: those it lived itself, those only another copy lived, and rooms nobody has seen."""
import sys, os, time; n, sheet, orders, pat = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; C, SHARE = int(os.environ.get('COPIES', 2)), os.environ.get('SHARE', '1') == '1'; kinds = 'R9A8P2'; days, BT, STAY = int(os.environ.get('DAYS', 12)), 256, 16; F = [pat.replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)]
sys.path[:0] = ['night', 'fast9', '.', 'gates']; sys.argv = ['x', '-']
import torch, anyroom as Y, infant2 as I, night
J, DEV, K, A = Y.J, Y.DEV, I.K, I.A; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); ar = night.use(J); assert len(ar) == 1; p = J.load(F); OP = 1901858568; f = lambda x: ' '.join('%.3f' % float(v) for v in x); t0 = time.time()
@torch.no_grad()
def life(seed):
    M = 4; N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); kn = [kinds[d % len(kinds)] for d in range(days)] + list(kinds); ws = [I.WORLDS[k](N, g, True) for k in kn]
    for w in ws[1:]:
        if hasattr(w, 'wire') and hasattr(ws[0], 'wire'): w.wire = ws[0].wire
    for w in ws:
        w.floor = .2; w.drain = .05
        if hasattr(w, 'know') and w.know.dim() == 2: w.know[:] = 1.
    V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = [J.fresh(M, n, opts=OP) for _ in range(C)]; felt = [torch.zeros(N, 17, device=DEV) for _ in range(C)]; body = [(ws[0].store, ws[0].alive) for _ in range(C)]; back = {}
    def go(c, r, T, note=None):
        w = ws[r]; w.store, w.alive = body[c]; z = torch.zeros(T, M, device=DEV)
        for t in range(T):
            w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st[c] = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt[c]), st[c], OP); a = lg.reshape(N, A).argmax(1); rw, e, ok, pr, _ = w.step(a); felt[c] = J.felt_of(look, e, a, w.savour, al); z[t] = V(ok & (al > 0)).mean(1)
        body[c] = (w.store, w.alive); return z
    def sleep(cs):
        if SHARE and len(cs) > 1:
            D2, D3 = sum(st[c][7] for c in cs), sum(st[c][10] for c in cs)
            for c in cs: st[c] = (*st[c][:7], D2.clone(), *st[c][8:10], D3.clone(), *st[c][11:])
        for c in cs: st[c] = J.night(st[c])
    for d in range(days):
        go(d % C, d, BT)
        if d % C == C - 1 or d == days - 1: sleep(list(range(C)))
    order = torch.randperm(len(ws), generator=torch.Generator().manual_seed(seed)).tolist()
    for r in order: back[r] = go(0, r, STAY)[:8].mean(0); st[0] = J.night(st[0])
    own = [r for r in range(days) if r % C == 0]; oth = [r for r in range(days) if r % C]; m = lambda rs: torch.stack([back[r] for r in rs]).mean(0); return m(own), m(oth) if oth else m(own) * 0, m(range(days, len(ws)))
Q = [life(sheet + q) for q in range(orders)]; own, oth, nev = (torch.stack([q[j] for q in Q]).mean(0) for j in range(3)); print(time.strftime('%F %H:%M'), 'copies', C, 'added in the evening' if SHARE else 'each keeps its own', '| arm', os.environ['ARMS'], '| sheets', sheet, 'x', orders, '| lives', n)
print(f'  rooms it lived itself {f(own)} | rooms only another copy lived {f(oth)} | rooms nobody lived {f(nev)} | LEAD own {f(own - nev)} | LEAD of what others lived {f(oth - nev)} | seconds {time.time() - t0:.0f}', flush=True)
