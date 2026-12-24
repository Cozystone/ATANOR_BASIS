"""How many lives does even a perfect teacher need?  The whole brain may change; the right act is told at every beat. Train and test scores side by side, so that too little teaching and mere memorising can be told apart.
GPU=1 python teach.py BRAIN ROOMS N,N,.. STEPS"""
import os, sys
brain, rooms, ns, steps = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]); sys.argv = sys.argv[:1]; os.environ['ROOMS_'] = ''
import torch, frozen2 as Z, flock as F
from torch.nn import functional as T
if brain == 'new': torch.manual_seed(77); m = F.make('corr', 77); sd = {k: v.detach().float().to(F.DEV) for k, v in m.state_dict().items() if k != 'eye'}
else: sd = {k: v.float() for k, v in torch.load(brain, weights_only=True, map_location=F.DEV).items() if k != 'eye'}
p0 = {k: v[None] for k, v in sd.items()}; dv = Z.dv
for k in rooms:
    te = Z.walk(p0, k, 768, 5)
    for n in ns:
        tr = Z.walk(p0, k, n, 6); w = {a: b.clone().requires_grad_() for a, b in p0.items()}; op = torch.optim.Adam(w.values(), 1e-3); g = torch.Generator(**dv).manual_seed(1); out = []
        for s in range(steps + 1):
            q = torch.randperm(n, generator=g, **dv)[:256]; lg = Z.run(w, tr, q); on = tr[5][:, q]; loss = T.cross_entropy(lg[on], tr[4][:, q][on]); op.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(w.values(), 1.); op.step()
            if s in (100, 200, 400, 800, 1600, 3200) or s == steps:
                with torch.no_grad(): a = Z.score(Z.run(w, te).argmax(-1) == te[4], te); m_ = min(n, 768); sub = [x[:, :m_] for x in tr]; b = Z.score(Z.run(w, sub).argmax(-1) == sub[4], sub); out.append(f'{s}: {b:.2f}/{a:.2f}')
        print(f'{os.path.basename(brain)[7:-3]:26s} room {k} lives {n:5d} | steps: lived/unlived ' + '  '.join(out) + f' | knower {Z.score(te[6], te):.2f}', flush=True)
