"""keeping or growing? (12-30 00:55, the question three of the table put)   A room of a kind never seen in this life, entered (a) newborn, (b) after DAYS days in OTHER rooms of that same kind, (c) after DAYS days in rooms of other kinds; a night after every day.
(b)-(a) = what living in a kind gives for the next room of the kind, (c)-(a) = what mere age does.   ARMS=... PAT=..SEED.. python night/grow.py LIVES SHEET KINDS      env DAYS=5 BT=128
C E S were never lived before birth (gate 4's), so only there is a gist left to be found in life; R 9 A were lived in childhood"""
import sys, os, time; sys.path[:0] = ['night', 'fast9', '.', 'gates', 'body', 'tmp']; n, sheet, kinds = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; sys.argv = ['x', '-']
import torch, anyroom as Y, infant2 as I, night
J, DEV, A = Y.J, Y.DEV, I.A; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); DAYS, BT = int(os.environ.get('DAYS', 5)), int(os.environ.get('BT', 128)); OP = 1901858568
ar = night.use(J); names = os.environ['ARMS'].split(';'); S = len(ar); M = 4 * S; N = M * n; p = J.load([os.environ['PAT'].replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)] * S); V = lambda x: x.view(M, n, *x.shape[1:]).float(); f = lambda x: ' '.join('%.2f' % float(v) for v in x); t0 = time.time()
def room(k, g):
    w = I.WORLDS[k](N, g, True); w.floor = .2; w.drain = .05
    if hasattr(w, 'know') and w.know.dim() == 2: w.know[:] = 1.
    for q, v in list(w.__dict__.items()):      # every arm meets the same rooms
        if q != 'i' and torch.is_tensor(v) and v.dim() and v.shape[0] == N: v[:] = v[:4 * n].repeat(S, *[1] * (v.dim() - 1)).clone()      # 'i' is the room's own row counter: copying it paid a child from another arm's room (12-30 00:50, found by the colleague na; the readings g1 and g2 before this line are void)
    return w
@torch.no_grad()
def go(w, st, felt, store, T):
    w.store, w.alive = store.clone(), torch.ones(N, dtype=torch.bool, device=DEV); out = []
    for t in range(T):
        w.sense(); look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, OP); a = lg.reshape(N, A).argmax(1); rw, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, w.savour, al); out.append(V(ok & (al > 0)).mean(1))
    return torch.stack(out), st, felt, w.store
print(time.strftime('%F %H:%M'), 'lives', n, 'sheet', sheet, 'days', DAYS, 'of', BT, 'looks |', os.environ['PAT'], flush=True); G_ = []
for j, k in enumerate(kinds):
    R = {}
    for way in 'abc':
        g = torch.Generator(device=DEV).manual_seed(sheet + 10 * j); last = room(k, g); s0 = last.store.clone(); st, felt, store = J.fresh(M, n, opts=OP), torch.zeros(N, 17, device=DEV), s0; oth = [x for x in 'CESR9A' if x != k]
        for d in range(0 if way == 'a' else DAYS): _, st, felt, store = go(room(k if way == 'b' else oth[d % 5], g), st, felt, store, BT); st = J.night(st)
        o = go(last, st, felt, s0, 24)[0]; R[way] = (o[:8].mean(0), o[8:].mean(0)); del st
    for i, nm in enumerate(names):
        s = slice(4 * i, 4 * i + 4); a, b, c = R['a'], R['b'], R['c']; print(f'{k} {nm[:46]:46s} looks 1-8: newborn {f(a[0][s])} | after {DAYS} of its kind {f(b[0][s])} | after {DAYS} of others {f(c[0][s])} | KIND {float((b[0] - a[0])[s].mean()):+.3f} AGE {float((c[0] - a[0])[s].mean()):+.3f} || looks 9-24: KIND {float((b[1] - a[1])[s].mean()):+.3f} AGE {float((c[1] - a[1])[s].mean()):+.3f}', flush=True)
        G_.append((k, i, float((b[0] - c[0])[s].mean()), float((b[1] - c[1])[s].mean())))
for i, nm in enumerate(names):
    q = [x for x in G_ if x[1] == i]; new = [x for x in q if x[0] in 'CES']; print(f'== {nm[:46]:46s} kind over mere age, never-lived kinds: looks 1-8 {sum(x[2] for x in new) / max(len(new), 1):+.3f}, 9-24 {sum(x[3] for x in new) / max(len(new), 1):+.3f} | all kinds {sum(x[2] for x in q) / len(q):+.3f} {sum(x[3] for x in q) / len(q):+.3f}')
print('seconds', round(time.time() - t0), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
