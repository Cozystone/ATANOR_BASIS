"""The same hand-made being as handlands.py ('clean': quick sheets emptied at the doors, the record kept), with the rule of the real bank (S += rate * error * key, key of 12 cells over the root of 12) and three ways to make a key of several senses:
   add    tanh(sum of what every ear hears)                        the bank as built 12-25 13:30
   prod   product over the ears of tanh(wires . sense + bias)       a cell speaks for a conjunction; an ear that is shut gives a constant
   norm   the same, the key brought to length 1 (divisive normalisation)
   prodon, normon, addon: no bias in an open ear, and the lamp has two wires, one for lit and one for dark (as the eye has cells for on and for off)
   PYTHONUTF8=1 python tmp/bankprice/handconj.py LIVES_A_KIND SEED"""
import os, sys, time; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '8'); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast5/judge']
import torch, judge5 as J5; from judge5 import L, Rooms
N1, SEED = int(ARG[0]), int(ARG[1]); K, D = 3, 8; r01 = lambda g, *z: torch.rand(*z, generator=g) * 2 - 1
COMBOS = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1)]
def ears(kind, n, g):
    if kind.startswith('told'): c = COMBOS * (int(kind[4:]) // 6); return torch.tensor(c).float()[None].expand(n, -1, -1), torch.tensor([.93] * 6 + [.995] * (len(c) - 6))[None].expand(n, -1)
    G = int(kind[3:]); e = (torch.rand(n, G, 4, generator=g) < .5).float(); none = e.sum(2) == 0; e[none] = torch.eye(4)[torch.randint(0, 4, (int(none.sum()),), generator=g)]; return e, torch.sigmoid(torch.rand(n, G, generator=g) * 2.5 + .5 + 1.5)
@torch.no_grad()
def live(kind, C, beta, lam, how, form, gain, rate):
    N = 18 * N1; g = torch.Generator().manual_seed(SEED); pre = torch.Generator().manual_seed(SEED + 77); q = torch.arange(18).repeat_interleave(N1); cross = L.ENDS[1 + torch.randint(0, 23, (N,), generator=pre)]; w = type('X', (Rooms,), dict(mine=q, cross=cross))(N, g, True, lawless=how == 'new law'); h = torch.Generator().manual_seed(SEED + 5)
    e, keep = ears(kind, N, h); G = e.shape[1]; sz = (D, K, 1, D); W = [r01(h, N, G, C, z) * e[:, :, i, None, None] * gain for i, z in enumerate(sz)]; B = [torch.where(e[:, :, i, None] > 0, r01(h, N, G, C) * gain * (0. if 'on' in form else 1.), 1.5 if 'on' not in form else 9.) for i in range(4)]; OFF_ = r01(h, N, G, C) * e[:, :, 2, None] * gain; S = torch.zeros(N, G, C); R = torch.zeros(N, G); EAR = torch.where(e > 0, .88, .12)
    if 'soft' in form: W = [r01(h, N, G, C, z) * gain for z in sz]; OFF_ = r01(h, N, G, C) * gain      # every ear has its wires; how much each counts is a dial, open (.88) or nearly shut (.12) at birth
    i = torch.arange(N); wrong = []; inv = torch.zeros(N, 4, dtype=torch.long)
    for t in range(128):
        w.sense(); d = w.door
        if how == 'forgotten': S[d] = 0; R[d] = 0
        else: S = torch.where((d[:, None] & (keep < .985))[..., None], 0., S)
        inv.scatter_(1, w.wire, torch.arange(4)[None].expand(N, 4)); f = [torch.einsum('ngcd,nkd->nkgc', W[0], w.look), W[1].permute(0, 3, 1, 2), (torch.einsum('ngc,n->ngc', W[2][..., 0], w.lamp) + (torch.einsum('ngc,n->ngc', OFF_, 1 - w.lamp) if 'on' in form else torch.einsum('ngc,n->ngc', -2 * W[2][..., 0], 1 - w.lamp) if 'pm' in form else 0.))[:, None], torch.einsum('ngcd,nd->ngc', W[3], w.sound)[:, None]]
        if form.startswith('add'): key = torch.tanh(f[0] + f[1] + f[2] + f[3]) / C ** .5
        else:
            key = 1.
            for j_, (x, b) in enumerate(zip(f, B)): key = key * (torch.tanh(x + b[:, None]) if 'soft' not in form else 1 + EAR[:, None, :, j_, None] * (torch.tanh(x) - 1))
            key = key / ((key * key).sum(3, keepdim=True) + 1e-3).sqrt() if form.startswith('norm') else key / C ** .5
        p = (key * S[:, None]).sum(3); tr = (-beta * (R - R.min(1, keepdim=True)[0])).softmax(1); v = (p * tr[:, None]).sum(2) + 1e-5 * torch.rand(N, 3, generator=pre); to = v.argmax(1); _, end, ok, _, _ = w.step(inv[i, to]); y = torch.where(ok, 1., -.5); er = y[:, None] - p[i, to]; k = key[i, to]; wrong.append(~ok)
        S = S * keep[..., None] + rate * er[..., None] * k; R = lam * R + er ** 2
    return torch.stack(wrong, 1).view(18, N1, 16, 8).float().sum(3)
GR = J5.GROUPS; LB = dict(lamp=(2, 3, 8, 9, 14, 15), bell=(4, 5, 10, 11, 16, 17)); f = lambda x: '%.2f' % x
if __name__ == '__main__':
    torch.set_num_threads(8); print('wrong of 8 in rooms 9-16 / the same with the record lost too at every door; learner: thing .99 thing+sign 1.33 place .99 place+sign 1.35 taste .25 taste+sign .28, all .91')
    for a in ARG[2:]:
        kind, C, beta, form, gain, rate = a.split(','); t0 = time.time(); z = {h: live(kind, int(C), float(beta), .98, h, form, float(gain), float(rate)) for h in ('clean', 'forgotten')}; x = z['clean']; la, lf = [z[h][:, :, 8:].mean((1, 2)) for h in ('clean', 'forgotten')]
        print(f'{a:28s} | room 1 {f(x[:, :, 0].mean())} rooms 2-4 {f(x[:, :, 1:4].mean())} rooms 9-16 {f(la.mean())}/{f(lf.mean())} | ' + ' '.join(f'{k} {f(la[list(q)].mean())}/{f(lf[list(q)].mean())}' for k, q in GR.items()) + ' | ' + ' '.join(f'{k} {f(la[list(q)].mean())}' for k, q in LB.items()) + f' ({time.time() - t0:.0f} s)', flush=True)
