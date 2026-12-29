"""seat maker, 12-30 04:15, asked by 이끔 (wall 6): copies that lived on for a day (night/live/f4, f5) in the twenty-four rooms nobody measured, without learning anything there.  Two ways of counting, as na asked (night/strict/two_counts.py):
   right   as the exam counts it: a full child that rests at a call is counted wrong
   knows   if it had to touch one of the three just then, would it be the best one?
Beside every room: the brain at birth, and the same with its memory wiped at every look.  The closed rooms z l C E S are not among the twenty-four and are refused.
FOOD=1 python day_read.py OUT LIVES DICE FILE      (f4: FOOD=1)"""
import sys, os, time; HU = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/hurt.py'; OUT, N, DICE, FILE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; BR = os.environ.get('BRAIN', 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'); FOOD = os.environ.get('FOOD') == '1'; ROOMS = os.environ.get('ROOMS', 'BTMVX()<>xoiuh013456dejk'); assert not set(ROOMS) & set('zlCES')
sys.argv = [HU, 'x', BR, str(N), str(DICE), 'all']; src = open(HU, encoding='utf-8').read(); __file__ = HU; pre, post = src.split("T = torch.load(ARG[0]")[0], src.split("# real things and real voices", 1)[1].split("if __name__")[0]
if FOOD:      # the gift must be there before the brain's own code
    b = "import torch, numpy as np, anyroom as Y\n"; assert pre.count(b) == 1 and pre.count('OP = 1901858568') == 1
    pre = pre.replace(b, "sys.path.append('../na_check'); import gift\n" + b).replace('OP = 1901858568', 'OP = gift.OP')
exec(pre)
A = Y.A; b0 = E.load([BR]); L_ = torch.load(FILE, map_location='cpu', weights_only=False); th = (L_['th'] if isinstance(L_, dict) else torch.stack([torch.cat([q[k].reshape(-1) for k in E.OFF]) for q in L_])).to(DEV).float()      # a file of pair.py, or the brains of an uncut life
assert th.shape[1] == b0.shape[1]; T0 = E.OFF['bank.trust'][0] if 'bank.trust' in E.OFF else None
if FOOD: b0[:, T0] = float(np.log(.3)); print('trust in the copies', [round(float(x), 3) for x in th[:, T0]], 'at birth', round(float(b0[0, T0]), 3))
arms = [f'{L_["kinds"]}/0/{a}/{b:.1e}' for a, b in zip(L_['name'], L_['step'])] if isinstance(L_, dict) else torch.load(os.path.dirname(FILE) + '/now.pt', map_location='cpu', weights_only=False)['arms']; arm = ['at birth'] + ['/'.join(a.split('/')[2:]) for a in arms]; LIVED = set(''.join(a.split('/')[0] for a in arms)); assert len(arms) == len(th); th = torch.cat([b0, th]); M = len(th); G = list(dict.fromkeys(arm)); sel = {g: [i for i, a in enumerate(arm) if a == g] for g in G}
exec("# real things" + post.split('\n', 1)[0] + '\n' + post.split('\n', 1)[1])
HID = os.environ.get('AS') != 'reared'      # the exam opens its rooms in the hidden form (settings kept from rearing, nobody slips); night/strict/two_counts.py opened them as reared until 04:25
def count(p, k, n, seed, wiped=False, T=64, floors=(.2,)):      # night/strict/two_counts.py, with a wiped memory as a third way
    M_ = len(p['where']); N_ = M_ * n; g = torch.Generator(device=DEV).manual_seed(seed + ord(k)); w = I.WORLDS[k](N_, g, HID); w.floor = floors[0]; w.harm = 1.; w.room = k; w.wide = n; V = lambda x: x.view(M_, n, *x.shape[1:]).float(); st = J.fresh(M_, n, opts=OP); felt = torch.zeros(N_, 17, device=DEV); S = torch.zeros(7, N_, device=DEV); f = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N_, device=DEV)
    for t in range(T):
        if wiped: st = J.fresh(M_, n, opts=OP); felt = torch.zeros_like(felt)
        w.sense(); w.lived = w.alive; look, lamp, store, al = w.look.float(), f(w.lamp), w.store.float(), w.alive.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(N_, 8, device=DEV); lg, v, _, st = J.beat(p, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(N_, A); a = lg.argmax(1); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((N_,), 3, device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N_, A)
        pick = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, ok, pr, _ = w.step(a); pr = pr.float(); on = pr * (best < 3).float(); full, low = (store > .9).float(), (store < .5).float(); rest = (e == 3).float()
        S += torch.stack([ok.float() * pr, pr, (pick == best).float() * on, on, rest * on, rest * on * low, on * low]); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
    q = S.view(7, M_, n).sum(2); return torch.stack([q[0] / q[1].clamp(min=1), q[2] / q[3].clamp(min=1), q[4] / q[3].clamp(min=1), q[5] / q[6].clamp(min=1)]).cpu()
if __name__ == '__main__':
    t0 = time.time(); print(time.strftime('%F %T'), FILE, 'born as', BR[-14:-8], 'lived', ''.join(sorted(LIVED)), 'FOOD', FOOD, 'copies', {g: len(sel[g]) for g in G}, 'lives', N, 'dice', DICE, 'rooms', ''.join(k for k in ROOMS if k not in LIVED), '(left out, for it lived them:', ''.join(k for k in ROOMS if k in LIVED) + ')', flush=True); R = {}
    for k in 'T8': a = Y.lives(E.named(th[:3]), [(k, N)], OP, DICE, True, floors=(.2,))[k][0].cpu(); b = count(E.named(th[:3]), k, N, DICE - ord(k))[0]; print('the very same lives counted by the exam and by me, room', k, [round(float(x), 5) for x in a], [round(float(x), 5) for x in b], flush=True)
    for k in ROOMS:
        if k in LIVED: continue
        try: x = torch.cat([count(E.named(th[m:m + 7]), k, N, DICE) for m in range(0, M, 7)], 1); w = count(E.named(th[:1]), k, N, DICE, True)
        except Exception as e: print(k, 'cannot be lived here:', repr(e)[:140], flush=True); continue
        R[k] = (x, w); print(f'{k} at birth right {float(x[0, 0]):.3f} knows {float(x[1, 0]):.3f} (wiped {float(w[0, 0]):.2f} {float(w[1, 0]):.2f}; rests at {float(x[2, 0]):.2f}, hungry {float(x[3, 0]):.2f}) |', ' | '.join(f'{float((x[0, sel[g]] - x[0, 0]).mean()):+.3f} {float((x[1, sel[g]] - x[1, 0]).mean()):+.3f}' for g in G[1:]), f'| {time.time() - t0:.0f} s', flush=True)
    torch.save(dict(R=R, arm=arm, dice=DICE, lives=N, file=FILE), HU.replace('hurt.py', OUT + '.pt')); se = lambda d: float(d.mean(0).std() / d.shape[1] ** .5) if d.shape[1] > 1 else 0.
    for c, name in ((0, 'right'), (1, 'knows')):
        use = [k for k in R if float(R[k][0][c, 0] - R[k][1][c, 0]) > .08]; print(f'{name}: change against birth, mean over the {len(use)} rooms where memory helped at birth ({"".join(use)}), ~ over copies; rooms that lost more than .02; worst')
        for g in G[1:]: d = torch.stack([R[k][0][c, sel[g]] - R[k][0][c, 0] for k in use]); m = d.mean(1); o = m.argsort()[:5]; print(f'   {g:26s} {float(d.mean()):+.4f}~{se(d):.4f} | {int((m < -.02).sum())} lost | worst', ' '.join('%s%+.3f' % (use[i], m[i]) for i in o), flush=True)
    print('%.0f s' % (time.time() - t0))
