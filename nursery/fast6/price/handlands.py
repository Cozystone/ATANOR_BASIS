"""What a bank of sheets can be asked in the world of lands, by a hand-made being that knows its own hands and always reaches for the place it foresees best (wrong acts of 8 in rooms 9-16, by kind of land).  Slow rooms of the judge, processor only.
   Every sheet hears some of {look, place, lamp, sound} through random wires, foresees the worth of a touch, is mended by its own error under its own pace of forgetting; how badly it foresaw is remembered; the being listens by softmax(-beta * record).
   PYTHONUTF8=1 python tmp/bankprice/handlands.py LIVES_A_KIND SEED"""
import os, sys, time; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '8'); ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path[:0] = ['fast5/judge']
import torch, judge5 as J5; from judge5 import L, Rooms
N1, SEED = int(ARG[0]), int(ARG[1]); K, D = 3, 8; r01 = lambda g, *z: torch.rand(*z, generator=g) * 2 - 1
def sheets(kind, n, g):
    """ears (G x 4: look, place, lamp, sound), pace of forgetting a second (G), rate"""
    if kind == 'lot': e = (torch.rand(n, 8, 4, generator=g) < .5).float(); none = e.sum(2) == 0; e[none] = torch.eye(4)[torch.randint(0, 4, (int(none.sum()),), generator=g)]; return e, torch.sigmoid(torch.rand(n, 8, generator=g) * 2.5 + .5 + 1.5), torch.full((n, 8), .8)
    if kind == 'told': c = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1)]; e = torch.tensor(c * 2).float()[None].expand(n, -1, -1); return e, torch.tensor([.93] * 6 + [.995] * 6)[None].expand(n, -1), torch.tensor([.9] * 6 + [.5] * 6)[None].expand(n, -1)
    if kind == 'told16': c = [(1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1)]; return sheets('told', n, g)
    if kind == 'one': return torch.ones(n, 1, 4), torch.full((n, 1), .97), torch.full((n, 1), .8)      # one sheet that hears everything: like the present second sheet
    if kind == 'lot24': e = (torch.rand(n, 24, 4, generator=g) < .5).float(); none = e.sum(2) == 0; e[none] = torch.eye(4)[torch.randint(0, 4, (int(none.sum()),), generator=g)]; return e, torch.sigmoid(torch.rand(n, 24, generator=g) * 2.5 + .5 + 1.5), torch.full((n, 24), .8)
@torch.no_grad()
def live(kind, C, beta, lam, loud, how='plain', sharp=1., bind='add', only=False):
    """loud: strength of the wires of lamp and sound beside those of look and place"""
    N = 18 * N1; g = torch.Generator().manual_seed(SEED); pre = torch.Generator().manual_seed(SEED + 77); q = torch.arange(18).repeat_interleave(N1); cross = L.ENDS[1 + torch.randint(0, 23, (N,), generator=pre)]; w = type('X', (Rooms,), dict(mine=q, cross=cross))(N, g, True, lawless=how == 'new law'); h = torch.Generator().manual_seed(SEED + 5)
    e, keep, rate = sheets(kind, N, h); G = e.shape[1]; W = [r01(h, N, G, C, z) * e[:, :, i, None, None] * s for i, (z, s) in enumerate(((D, sharp * 1.7), (K, sharp), (1, sharp * loud), (D, sharp * loud * 1.7)))]; S = torch.zeros(N, G, C); R = torch.zeros(N, G); i = torch.arange(N); wrong = []; inv = torch.zeros(N, 4, dtype=torch.long)
    for t in range(128):
        w.sense(); d = w.door
        if how == 'forgotten': S[d] = 0; R[d] = 0
        if how == 'clean': S = torch.where((d[:, None] & (keep < .985))[..., None], 0., S)      # what a core that notices new things can do: the quick sheets are emptied at the door, how well each foresaw is kept
        inv.scatter_(1, w.wire, torch.arange(4)[None].expand(N, 4)); look = w.look      # look: N x 3 x 8
        base = torch.einsum('ngc,n->ngc', W[2][..., 0], w.lamp) + torch.einsum('ngcd,nd->ngc', W[3], w.sound); own = torch.einsum('ngcd,nkd->nkgc', W[0], look) + W[1].permute(0, 3, 1, 2)
        if bind == 'add': key = torch.tanh(own + base[:, None]) / C ** .5
        elif bind == 'turn': key = torch.tanh(own) * torch.where(e[:, None, :, 2:].sum(3, keepdim=True) > 0, torch.sign(torch.einsum('ngc,n->ngc', W[2][..., 0], w.lamp * 2 - 1) + torch.einsum('ngcd,nd->ngc', W[3], w.sound))[:, None], 1.) / C ** .5      # the sign turns the key: every cell of the key keeps or flips with what lamp and sound say
        elif bind == 'gate': key = torch.tanh(own) * torch.where(e[:, None, :, 2:].sum(3, keepdim=True) > 0, (torch.einsum('ngc,n->ngc', W[2][..., 0], w.lamp * 2 - 1) + torch.einsum('ngcd,nd->ngc', W[3], w.sound) > 0).float()[:, None] * 1.41, 1.) / C ** .5      # lamp and sound silence half of the cells
        if only: tr_true = ((e[:, :, 0] == (w.follows != 1).float()[:, None]) & (e[:, :, 1] == (w.follows == 1).float()[:, None]) & (e[:, :, 2] == (w.sign == 1).float()[:, None]) & (e[:, :, 3] == (w.sign == 2).float()[:, None])).float()
        p = (key * S[:, None]).sum(3)      # N x 3 x G
        tr = tr_true / tr_true.sum(1, keepdim=True) if only else (-beta * (R - R.min(1, keepdim=True)[0])).softmax(1); v = (p * tr[:, None]).sum(2) + 1e-5 * torch.rand(N, 3, generator=pre); to = v.argmax(1); _, end, ok, _, _ = w.step(inv[i, to]); y = torch.where(ok, 1., -.5); assert bool((end == to).all()); er = y[:, None] - p[i, to]; k = key[i, to]; wrong.append(~ok)
        S = S * keep[..., None] + (rate * er / ((k * k).sum(2) + .05))[..., None] * k; R = lam * R + er ** 2
    x = torch.stack(wrong, 1).view(18, N1, 16, 8).float().sum(3); return x
GR = J5.GROUPS; f = lambda x: '%.2f' % x
if __name__ == '__main__':
    print('wrong of 8 in rooms 9-16 | learner (told nothing, perfect): thing .99 thing+sign 1.33 place .99 place+sign 1.35 taste .25 taste+sign .28, all .91'); torch.set_num_threads(8)
    for kind, C, beta, lam, loud, sharp, bind, only in (('told', 12, 1, .98, 1, 2., 'add', True), ('told', 24, 1, .98, 2, 3., 'add', True), ('told', 96, 1, .98, 2, 3., 'add', True), ('told', 12, 1, .98, 1, 2., 'turn', True), ('told', 24, 1, .98, 1, 2., 'turn', True), ('told', 12, 1, .98, 1, 2., 'gate', True), ('told', 24, 1, .98, 1, 2., 'gate', True), ('told', 12, 1, .98, 1, 2., 'turn', False), ('told', 24, 1, .98, 1, 2., 'turn', False), ('told', 24, 2, .98, 1, 2., 'turn', False), ('told', 24, 1, .98, 1, 2., 'gate', False), ('lot', 12, 1, .98, 1, 2., 'turn', False), ('lot24', 12, 1, .98, 1, 2., 'turn', False)):
        t0 = time.time(); z = {h: live(kind, C, beta, lam, loud, h, sharp, bind, only) for h in ('clean', 'forgotten')}; x = z['clean']; la, lf = [z[h][:, :, 8:].mean((1, 2)) for h in ('clean', 'forgotten')]; print(f'{kind:6s} cells {C} beta {beta} sharp {sharp} {bind} {"TOLD WHICH SHEET" if only else ""} | room 1 {f(x[:, :, 0].mean())} rooms 2-4 {f(x[:, :, 1:4].mean())} rooms 9-16 {f(la.mean())} (record lost too {f(lf.mean())}) | ' + ' '.join(f'{k} {f(la[list(q)].mean())}/{f(lf[list(q)].mean())}' for k, q in GR.items()) + f' ({time.time() - t0:.0f} s)', flush=True)
