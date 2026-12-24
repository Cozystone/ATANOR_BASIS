"""The ceiling: a perfect mind that knows every law its homes could have, and nothing else. It weighs them all exactly (for a given moment the states are independent, so 9 x 22 hypotheses are enough) and takes the likeliest food.
python sage.py open|nosound      laws that do not change"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
fam = sys.argv[1]; sys.argv = sys.argv[:1]
import torch, laws as Lw, infant2 as I
from infant2 import K, D, A, PERMS
PW = torch.tensor(dict(open=[.25, .3, .3, .15], nosound=[.4, .6, 0., 0.])[fam]); PH = torch.tensor([.34 / 3] * 3 + [.33 / 3] * 3 + [.33 / 16] * 16); NS = [1, 2, 2, 4]
@torch.no_grad()
def play(f, n=600, beats=256, seed=5):
    g = torch.Generator().manual_seed(seed); I.Base.floor = .2; w = Lw.room('k', **f)(n, g, True); i = torch.arange(n); G = [torch.zeros(n, k, 22) for k in NS]; Q = ((PERMS == torch.arange(A)).all(1).float() * .5 + .5 / 24).expand(n, -1).clone(); ok = []; ar = torch.arange(K)
    for t in range(beats):
        w.sense(); lk = w.look; sg = torch.stack([lk[:, :, x // 2] * (1 - 2. * (x % 2)) for x in range(16)], 1); U = torch.cat([torch.stack([w.o == h for h in range(3)], 1), (ar == ar[:, None])[None].expand(n, -1, -1), sg == sg.amax(2, keepdim=True)], 1).float()
        st = [torch.zeros(n, dtype=torch.long), w.lampnow.long(), w.bell.long(), w.lampnow.long() + 2 * w.bell.long()]; post = [(q + PH.log()).softmax(2) for q in G]; ev = torch.stack([(q + PH.log()).logsumexp(2).sum(1) for q in G], 1) + PW.clamp(min=1e-30).log(); pw = ev.softmax(1); pred = sum(pw[:, m, None] * torch.einsum('nh,nhj->nj', post[m][i, st[m]], U) for m in range(4)); a = ((Q[:, :, None] * torch.nn.functional.pad(pred, (0, 1))[:, PERMS]).sum(1) + 1e-6 * torch.rand(n, A, generator=g)).argmax(1); vv = w.v.clone(); ok.append(w.eff(a) == w.best); r, e, _, _, _ = w.step(a); j = e.clamp(max=K - 1); hit = (vv[i, j] > 0).float(); T = (e < K).float()
        like = torch.where(U[i, :, j] == hit[:, None], 0., -4.6) * T[:, None]
        for m in range(4): G[m][i, st[m]] += like
        Q = Q * (PERMS[:, a].T == e[:, None]).float().clamp(min=1e-4); Q = Q / Q.sum(1, keepdim=True)
    ok = torch.stack(ok).float().mean(1); return [ok[24:64].mean().item(), ok[8:16].mean().item(), ok[16:32].mean().item(), ok[32:64].mean().item(), ok[128:256].mean().item()]
print(f'perfect mind that knows the family "{fam}" | beats 24-64, then 8-16 16-32 32-64 128-256')
for grp, d in Lw.GROUPS.items():
    c = {k: play(f) for k, f in d.items() if f['turn'] == 0 and grp != 'NEW'}
    for k, v in c.items(): print(f'  {k:16s} ' + ' '.join(f'{x:.2f}' for x in v), flush=True)
