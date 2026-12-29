# seat na, 12-30: the fair rival without a mind on the raw numbers (it is not told what the clues are, as the counting table is).  Every sense is linked with every other by one plain patch of links (outer product, one-shot delta rule on the food felt, own surprise for every patch); patches are trusted by how well they foretold the food in this life.
#   python rawrival.py N [noise]       senses: shape colour place lamp sound sound-before;  1: single senses, 2: + pairs, 3: + threes
import sys, os, itertools; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; import torch, roomLot as RL, infant2 as I; from torch.nn import functional as F
torch.set_num_threads(5); N = int(ARG[0]); NOISE = float(ARG[1]) if len(ARG) > 1 else 0.; u = lambda x: F.normalize(x, dim=-1)
def live(cl, order, seed=21, eta=.7, sharp=3., fade=.98, look_whole=False, N=N):
    g = torch.Generator().manual_seed(seed); w = cl(N, g, True); w.floor = .2; i = torch.arange(N); bef = torch.zeros(N, 8); SE = [0, 1, 2, 3, 4, 5]; SETS = [s for k in range(1, order + 1) for s in itertools.combinations(SE, k)]; G = len(SETS); dim = [4, 4, 3, 2, 8, 8]; W = [torch.zeros(N, int(torch.tensor([dim[c] for c in s]).prod())) for s in SETS]; E = torch.zeros(N, G); tr_mean = torch.zeros(G)
    for t in range(64):
        w.sense(); L = w.look + NOISE * torch.randn(w.look.shape, generator=g); snd = w.sound + NOISE * torch.randn(w.sound.shape, generator=g) if torch.is_tensor(w.sound) else torch.zeros(N, 8); lamp = w.lamp.float() if torch.is_tensor(w.lamp) else torch.zeros(N); ex = lambda x: x[:, None].expand(N, 3, -1)
        X = [u(L[..., :4]), u(L[..., 4:8]), torch.eye(3).expand(N, 3, 3), ex(torch.stack([lamp, 1 - lamp], 1)), ex(u(snd)), ex(u(bef)) if t else torch.zeros(N, 3, 8)]; ph = []
        for s in SETS:
            f = X[s[0]]
            for c in s[1:]: f = (f[..., None] * X[c][..., None, :]).flatten(2)
            ph.append(f)
        q = torch.stack([(f * w_[:, None]).sum(2) for f, w_ in zip(ph, W)], 1); tr = (-sharp * E).softmax(1); a = ((q * tr[..., None]).sum(1) + 1e-3 * torch.rand(N, 3, generator=g)).argmax(1); best = w.best.clone(); r_ = (a == best).float() * 2 - 1      # the felt food, made even: +1 or -1
        for j, f in enumerate(ph): fa = f[i, a]; e = r_ - q[i, j, a]; W[j] += eta * e[:, None] * fa; E[:, j] = fade * E[:, j] + e ** 2 / 4
        if t >= 32: tr_mean += tr.mean(0) / 32
        bef = snd; w.step(a)
    top = tr_mean.argsort(descending=True)[:3].tolist(); r = torch.stack(w.right).float(); fr = torch.stack(w.fresh) if hasattr(w, 'fresh') and len(w.fresh) else None; return r.mean(1), ' '.join(''.join('SCPLNB'[c] for c in SETS[t_]) + ' %.2f' % float(tr_mean[t_]) for t_ in top), (float(r[40:][fr[40:]].mean()) if fr is not None else None)
if __name__ == '__main__':
    R3 = type('q3', (RL.Lot3,), dict(three=(RL.S, RL.P, RL.N_))); rooms = [(RL.NAME(p), type('q', (RL.Lot,), dict(only=p))) for p in RL.PAIRS + RL.ONES + RL.BEFORE] + [('SPN', R3), ('words', RL.Words)]
    for order in (1, 2, 3):
        out = {nm: live(cl, order) for nm, cl in rooms}; nine = sum(float(out[RL.NAME(p)][0][32:].mean()) for p in RL.PAIRS) / 9; early = sum(float(out[RL.NAME(p)][0][8:16].mean()) for p in RL.PAIRS) / 9
        print(f'patches up to {order} senses, noise {NOISE} | nine pairs: looks 8-16 {early:.2f}, last half {nine:.2f} |', ' '.join(f'{nm} {float(o[0][32:].mean()):.2f}' for nm, o in out.items()), '| words never heard %.2f' % out['words'][2], '| trusted most in SPN:', out['SPN'][1], '| in SP:', out['SP'][1], flush=True)
