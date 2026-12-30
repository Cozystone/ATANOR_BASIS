"""links_old.py N SHEET TAGFILE K WAY,WAY.. (12-30 10:55, speech): DO THE LINKS THAT TOOK THE GROWN EYE IN STILL KNOW THE ROOMS OF HER CHILDHOOD?   torch, processor, the plain brain ; behind room.py.
K children a birth and way (half of them where colour is the kind, half where shape is), each with her own links: every link that takes a look is multiplied by her eye and by one number (how much it had enlarged what she saw) ; nothing else is changed and there is no eye any more.   The sixteen rooms, N lives a room, the same dice as the same birth as born."""
import os, sys, time, math, numpy as np; N, SHEET, TF, K, WAYS = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5].split(','); S_ = 'WORK/'; HOWS = [float(x) for x in os.environ.get('HOWS', '.5,1').split(',')]; WAYS = [(w, h) for w in WAYS for h in HOWS]; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; E_ = os.environ.get; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I; torch.set_num_threads(int(E_('TH', 1))); torch.set_grad_enabled(False); OP = 1901858568; CHILD = E_('ROOMS', 'yIL892ADGHKNPRJm'); BI = E_('BIRTHS', '4286 4283 4284 4285').split(); t0 = time.time(); A4 = I.A
BLOCK = {'cell.weight_ih_l0': [0, 8, 16, 34], 'pre.weight': [J.H, J.H + 8, J.H + 16, J.H + 34], 'look.weight': [0], 'wide.weight': [0], 'after.weight': [0, 8, 16], 'eye2.weight': [0], 'bank.look': [0], 'bank.near': [0], 'see.weight': [0], 'past.weight': [0], 'bank.past': [0], 'bind.weight': [0]}
F = lambda b: f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt'; rows = [(b, 'born', 0) for b in BI] + [(b, w, k) for w in WAYS for b in BI for k in range(K)]; p = {k: v.clone() for k, v in J.load([F(b) for b, _, _ in rows]).items()}; M = len(rows); print('links that take a look:', [k for k in BLOCK if k in p], flush=True); r = np.random.RandomState(SHEET)
for m, (b, w, k) in enumerate(rows):
    if w == 'born': continue
    w, HALF = w
    Z = np.load(TF.replace('BIRTH', b)); A = Z['eyes'][-1].reshape(len(Z['ways']), int(Z['lives']), 8, 8)[list(Z['ways']).index(w)][k]; x = r.randn(4000, 8); x /= np.linalg.norm(x, axis=1, keepdims=True); B = (1 - HALF) * np.eye(8) + HALF * A; B = B * 8 ** .5 / np.linalg.norm(B); B = B * (1 / np.linalg.norm(x @ B.T, axis=1)).mean(); B = torch.tensor(B, dtype=torch.float32)
    for q, bl in BLOCK.items():
        if q in p:
            for c in bl: p[q][m][:, c:c + 8] = p[q][m][:, c:c + 8] @ B
V = lambda x: x.view(M, N, *x.shape[1:]).float(); out = {}
for x in CHILD:
    I.Base.floor = .2; one = I.WORLDS[x](N, torch.Generator().manual_seed(SHEET + ord(x)), True); n = M * N; g = torch.Generator().manual_seed(SHEET + ord(x)); w = I.WORLDS[x](n, g, True); st = J.fresh(M, N, opts=OP); fl = torch.zeros(n, 17); hit = ask = 0.
    for _ in range(I.L): w.sense(); look = w.look.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(fl), st, OP); a = lg.reshape(n, A4).argmax(1); al = w.alive.float(); rw, e, ok, pr, _ = w.step(a); hit = hit + V(ok & pr).sum(1); ask = ask + V(pr).sum(1); fl = J.felt_of(look, e, a, w.savour if hasattr(w, 'savour') else rw, al); led = st[3].view(n, A4, A4); led[torch.arange(n)[al > 0], a[al > 0]] = torch.eye(A4)[e[al > 0]]
    I.Base.floor = 0.; out[x] = (hit / ask.clamp(min=1)).numpy(); print(f'{time.strftime("%H:%M:%S")} room {x} born ' + ' '.join('%.2f' % v for v in out[x][:len(BI)]) + ' | ' + ' | '.join(f'{w[0]} x{w[1]:g} ' + ' '.join('%.2f' % out[x][[m for m, q in enumerate(rows) if q[0] == b and q[1] == w]].mean() for b in BI) for w in WAYS), flush=True)
al = np.stack([out[x] for x in CHILD]); born = {b: al[:, m] for m, (b, w, _) in enumerate(rows) if w == 'born'}
for w in WAYS:
    for nm, ev in (('all', (0, 1)), ('colour was the kind', (0,)), ('shape was the kind', (1,))):
        d = [np.stack([al[:, m] - born[b] for m, q in enumerate(rows) if q[0] == b and q[1] == w and q[2] % 2 in ev]).mean(0) for b in BI]; print(f'{w[0]:22s} x{w[1]:<4g} {nm:20s} | sixteen rooms against born ' + ' '.join('%+.3f' % v.mean() for v in d) + ' | worst rooms ' + ' '.join(','.join('%s%+.2f' % (CHILD[int(q)], v[int(q)]) for q in v.argsort()[:3]) for v in d), flush=True)
print('as born ' + ' '.join('%.3f' % born[b].mean() for b in BI) + f' | {time.time() - t0:.0f} s')
