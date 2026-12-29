"""gate 11 (gates/one11.py: one life never cut, DAYS days of BT looks, each day another room, no weight changes; then every room again in drawn order, STAY looks each, rooms never seen in between), the same rooms, dice, orders and line, but all orders, both arms (whole | what was kept is made blank before the return) and several keepings of the board of pairs in ONE batch.  Lines (12-25 18:52): lead of the first eight looks over rooms never seen >= .15; the older half >= .15; skill of later days not .03 below the first; the blank twin's lead under half.
   GIFTDIR=pair_gift PAIRS=1 SHEETS=16 [CPU=1] python ../na_check/eleven.py N SHEET KINDS DAYS BT KEEPS(3,9) BRAIN..        env ORDERS=4 FLOOR=.2      KEEPS: how much is added to the gate of keeping, for the patches only (old = the old self with the old trust, no board: OLDTRUST=1 without PAIRS)"""
import os, sys, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; import gift
import math, torch, plain_5 as J, anyroom as Y, infant2 as I; torch.set_num_threads(int(os.environ.get('TH', 8))); DEV, K, A = I.DEV, I.K, I.A
if torch.device(DEV).type == 'cuda': torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GBMEM', 3)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OLD = bool(os.environ.get('OLDTRUST')); op = 1901858568 if OLD else gift.OP; n, sheet, kinds, days, BT = int(ARG[0]), int(ARG[1]), ARG[2], int(ARG[3]), int(ARG[4]); KEEPS = [float(x) for x in ARG[5].split(',')]; files = ARG[6:]; STAY = 16; FL = float(os.environ.get('FLOOR', .2)); Q = int(os.environ.get('ORDERS', 4)); B, V2 = len(files), 2 * len(KEEPS); M, NN = V2 * B, Q * n; f = lambda x: ' '.join('%.3f' % float(v) for v in x)
p = J.load(files * V2)
if not OLD: p['bank.trust'][:, 0] = math.log(.3)
if 'pair.pace' in p:
    for v, k_ in enumerate(KEEPS): p['pair.pace'][2 * v * B:2 * (v + 1) * B, 1] = k_
kn = [kinds[d % len(kinds)] for d in range(days)] + list(kinds); R_ = len(kn)
def rooms(seed):
    g = torch.Generator(device=DEV).manual_seed(seed); ws = [I.WORLDS[k](B * n, g, True) for k in kn]
    for w in ws[1:]:
        if hasattr(w, 'wire') and hasattr(ws[0], 'wire'): w.wire = ws[0].wire
    for w in ws:
        w.floor = FL; w.drain = .05
        if hasattr(w, 'know') and w.know.dim() == 2: w.know[:] = 1.
    return ws
ORD = [torch.randperm(R_, generator=torch.Generator().manual_seed(sheet + q)).tolist() for q in range(Q)]; WS = [[rooms(sheet + q) for q in range(Q)] for _ in range(V2)]; body = [[(WS[v][q][0].store, WS[v][q][0].alive) for q in range(Q)] for v in range(V2)]
big = lambda f_: torch.stack([torch.stack([f_(v, q).view(B, n, -1) for q in range(Q)], 1) for v in range(V2)]).reshape(M, NN, -1).float()      # V2 B Q n -> M NN
T = days * BT + R_ * STAY; back, never_ = torch.zeros(R_, STAY, V2, B, device=DEV), None; end, first, alive_ = (torch.zeros(days, V2, B, device=DEV) for _ in range(3)); must = torch.zeros(R_, STAY, V2, B, device=DEV); t0 = time.time()
print(time.strftime('%H:%M:%S'), 'START lives', n, 'orders', Q, 'sheet', sheet, 'kinds', kinds, days, 'days of', BT, 'keeps', KEEPS, 'patches', getattr(J, 'PAT', []), 'old trust' if OLD else 'food', 'on', DEV, flush=True)
with torch.no_grad():
    st = J.fresh(M, NN, opts=op); blank = J.fresh(M, NN, opts=op); felt = torch.zeros(M, NN, 17, device=DEV); bl = torch.tensor([v % 2 == 1 for v in range(V2) for _ in range(B)], device=DEV)
    for s_ in range(T):
        at = [(s_ // BT, s_ % BT)] * Q if s_ < days * BT else [(ORD[q][(s_ - days * BT) // STAY], 1000 + (s_ - days * BT) % STAY) for q in range(Q)]; w = [[WS[v][q][at[q][0]] for q in range(Q)] for v in range(V2)]
        for v in range(V2):
            for q in range(Q): w[v][q].store, w[v][q].alive = body[v][q]; w[v][q].sense()
        if s_ == days * BT: st = tuple(x if j == 0 else torch.where(bl.view(M, *[1] * (x.dim() - 1)), y, x) for j, (x, y) in enumerate(zip(st, blank)))
        look = big(lambda v, q: w[v][q].look).view(M, NN, *w[0][0].look.shape[1:]); al = big(lambda v, q: w[v][q].alive.float()); g1 = lambda nm: big(lambda v, q: getattr(w[v][q], nm)).view(M, NN, *getattr(w[0][0], nm).shape[1:]); lg, _, _, st = J.beat(p, look, g1('store'), g1('lamp'), g1('sound'), felt, st, op); a = lg.argmax(2).view(V2, B, Q, n); E3 = lg[..., :3].argmax(2).view(V2, B, Q, n); F_ = torch.zeros(V2, B, Q, n, 17, device=DEV)
        for v in range(V2):
            for q in range(Q):
                w_ = w[v][q]; aa = a[v, :, q].reshape(-1); lk_, al_, b_ = w_.look, w_.alive.float(), w_.best.clone(); rw, e, ok, pr, _ = w_.step(aa); F_[v, :, q] = J.felt_of(lk_, e, aa, w_.savour if op & J.TASTE else rw, al_).view(B, n, 17); body[v][q] = (w_.store, w_.alive); z = (ok & (al_ > 0)).view(B, n).float().mean(1); r, t = at[q]
                if t >= 1000: back[r, t - 1000, v] += z / Q; must[r, t - 1000, v] += (E3[v, :, q].reshape(-1) == b_).view(B, n).float().mean(1) / Q
                else:
                    if t >= BT - min(64, BT // 2): end[r, v] += z / min(64, BT // 2) / Q
                    if t < 24: first[r, v] += z / 24 / Q
                    if t == BT - 1: alive_[r, v] += w_.alive.view(B, n).float().mean(1) / Q
        felt = F_.view(M, NN, 17)
        if s_ in (100, days * BT // 2): print('   ', time.strftime('%H:%M:%S'), 'look', s_, 'of', T, flush=True)
m = lambda x, rs, a, c: torch.stack([x[r, a:c].mean(0) for r in rs]).mean(0); old, nev = range(days // 2), range(days, R_)
for i, k_ in enumerate(KEEPS):
    L = {}
    for nm, v in (('whole', 2 * i), ('blank', 2 * i + 1)):
        ld = lambda rs, x=back: (m(x, rs, 0, 8) - m(x, nev, 0, 8))[v]; L[nm] = ld(range(days)); L[nm + 'old'] = ld(old); L[nm + 'late'] = end[days // 2:, v].mean(0) - end[:days // 2, v].mean(0)
        print(f'keep +{k_:g} {nm:5s} | back, looks 1-8: all {f(m(back, range(days), 0, 8)[v])} | older half {f(m(back, old, 0, 8)[v])} | never seen {f(m(back, nev, 0, 8)[v])} | looks 9-16 {f(m(back, range(days), 8, 16)[v])} never {f(m(back, nev, 8, 16)[v])} | lead {f(L[nm])} || if it had to take one: lead {f(ld(range(days), must))}, older half {f(ld(old, must))}\n      end of a day, first half {f(end[:days // 2, v].mean(0))} second {f(end[days // 2:, v].mean(0))} | alive at the end {f(alive_[-1, v])}')
        if nm == 'whole':
            for k in kinds: rs, ns = [r for r in range(days) if kn[r] == k], [r for r in nev if kn[r] == k]; print('      ', k, 'back', f(m(back, rs, 0, 8)[v]), '| never', f(m(back, ns, 0, 8)[v]), '| end of its days', f(end[rs, v].mean(0)))
            print('       lead by how many days ago (as lived: day 1 .. last):', ' '.join('%+.2f' % float((back[r, :8, v].mean(0) - m(back, [x for x in nev if kn[x] == kn[r]], 0, 8)[v]).mean()) for r in range(days)))
    ok = [L['whole'] >= .15, L['wholeold'] >= .15, L['wholelate'] >= -.03, L['blank'] < L['whole'] / 2]; print(f'keep +{k_:g} GATE 11 lines by birth', torch.stack(ok).tolist(), '| older half', f(L['wholeold']), '| later days less first', f(L['wholelate']), '| all four births', 'PASS' if torch.stack(ok).all() else 'NOT', flush=True)
print(time.strftime('%H:%M:%S'), 'END %.0f s' % (time.time() - t0))
