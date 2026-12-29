import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = sys.argv[1]; sys.argv = ['x', '-']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, mouth as M; from torch.nn import functional as F; torch.set_num_threads(6); torch.set_grad_enabled(False)
net = M.Mouth(); net.load_state_dict(torch.load(f, map_location='cpu')); 
for plan in ('train', 'exam'):
    g = torch.Generator().manual_seed(3); keep = []
    class R(M.Room):
        def sense(s): on = super().sense(); keep.append([s.held.clone(), s.o.clone(), s.food.clone(), s.meant, None]); return on
    old = M.Mouth.sheet
    def sheet(s, *a): r = old(s, *a); keep[-1][4] = r[4]; return r
    M.Mouth.sheet = sheet; Z, w = M.live(net, 1024, g, T=80, mute=True, plan=plan, room=R); M.Mouth.sheet = old
    held = torch.stack([k[0] for k in keep]); c = torch.stack([F.cosine_similarity(net.throat(k[4]), k[3].gather(1, k[1][..., None].expand(-1, 3, 8)), dim=2) for k in keep]); isf = torch.stack([k[1] == k[2][:, None] for k in keep]); all3 = torch.stack([torch.einsum('nkd,njd->nkj', F.normalize(net.throat(k[4]), dim=2), k[3] / 1.4) for k in keep]); best, who = all3.max(3); o = torch.stack([k[1] for k in keep]); ok = (best > .6) & (who == o); wrong = (best > .6) & (who != o)
    for nm, m in (('food', isf), ('others', ~isf)): mm = m & held[..., None]; print(plan, nm, 'likeness of what she would say to its name', round(float(c[mm].mean()), 2), '| understood as itself', round(float(ok[mm].float().mean()), 2), '| understood as another', round(float(wrong[mm].float().mean()), 2))
