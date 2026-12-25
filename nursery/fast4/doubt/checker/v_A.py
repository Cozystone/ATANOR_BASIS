"""checker, room A: own count of lives in which the hidden state never moves after the 20th second (the questions run from 20 to 63), with the original room (nursery.World, one look a second) and the practice infants' own net; exam form, and the lived form beside it.
   python v_A.py N SEED"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED = int(argv[1]), int(argv[2]); I = S5.I
@torch.no_grad()
def run(bs, op, n, seed, hid, floor=.2):
    p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt') for b in bs]); M = len(bs); B = M * n; g = torch.Generator().manual_seed(seed); I.Base.floor = floor; w = I.WA(B, g, hid); st = Pl.fresh(M, n, opts=op); felt = torch.zeros(B, 17); i = torch.arange(B); V = lambda x: x.view(M, n, *x.shape[1:]).float(); one = torch.eye(4); ST, HIT, ASK, BEST = [], [], [], []
    for t in range(64):
        w.sense(); al = w.alive.float(); look = w.look; ST.append(w.w.st.clone()); a = Pl.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, op, torch.ones(M, n)); st = a[3]; a = a[0].reshape(B, 4).argmax(1); r, e, ok, pr, _ = w.step(a); HIT.append(ok & pr); ASK.append(pr); felt = Pl.felt_of(look, e, a, r, al)
        if op & 1: led = st[3].view(B, 4, 4); k = al > 0; led[i[k], a[k]] = one[e[k]]
    I.Base.floor = 0.; return torch.stack(ST).view(64, M, n), torch.stack(HIT).view(64, M, n).double(), torch.stack(ASK).view(64, M, n).double()
G = {}
for b in range(4271, 4287): G.setdefault(GIFTS[b], []).append(b)
for hid, nm in ((True, 'exam form'), (False, 'lived form')):
    q = []
    for op, bs in G.items():
        ST, HIT, ASK = run(bs, op, N, SEED, hid); still = (ST[20:] == ST[20:21]).all(0); ever = (ST != ST[:1]).any(0); h, a = HIT.sum(0), ASK.sum(0)
        for m, b in enumerate(bs): s = still[m]; f = lambda k: float(h[m][k].sum() / a[m][k].sum().clamp(min=1)); q.append((float(s.double().mean()), f(s), f(~s), f(s | True), float((~ever[m]).double().mean())))
    q = torch.tensor(q); se = q.std(0) / 4; print(f'{nm}: lives still from 20 s on {float(q[:, 0].mean()):.3f} (se over the 16 {float(se[0]):.3f}, from {float(q[:, 0].min()):.3f} to {float(q[:, 0].max()):.3f}) | never moved at all {float(q[:, 4].mean()):.3f} | right in still lives {float(q[:, 1].mean()):.3f} ({float(se[1]):.3f}), in moving lives {float(q[:, 2].mean()):.3f} ({float(se[2]):.3f}), all {float(q[:, 3].mean()):.3f}', flush=True)
    s, r1 = float(q[:, 0].mean()), float(q[:, 1].mean())
    if hid: print(f'   to reach .883 with {s:.3f} still lives at {r1:.3f}: moving lives must be right in {(.883 - s * r1) / (1 - s):.3f}; for .594 alone the question does not arise the same way')
