"""Before she has ever said a word: what would she say of a thing never named in this life?  (listening only)"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); sys.argv = ['x', '-']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, pairs as Q; from torch.nn import functional as F; torch.set_num_threads(6); torch.set_grad_enabled(False); net = Q.Mouth2(); net.load_state_dict(torch.load(f, map_location='cpu'))
for way in ('new', 'old', 'apart'):
    keep = []; old = net.sheet
    def sheet(*a): r = old(*a); keep.append(r[2]); return r
    net.sheet = sheet; g = torch.Generator().manual_seed(11); Z, w = Q.live(net, 1500, g, T=60, plan='exam', way=way, mute=True); net.sheet = old; n_ = keep[50]; pos = (w.o == w.food[:, None]).long().argmax(1); m = net.throat(n_[w.i, pos].view(-1, 2, 8)); c = torch.einsum('nsd,nkd->nsk', F.normalize(m, dim=2), w.name / 1.4); b, k = c.max(2); a_, b_ = w.kinds[w.i, w.food, 0], w.kinds[w.i, w.food, 1]; ok1, ok2 = (k[:, 0] == a_) & (b[:, 0] > .6), (k[:, 1] == 3 + b_) & (b[:, 1] > .6); sel = (w.heardw >= 1).all(1)
    print(way, 'likeness of the first word', round(float(c[w.i, 0, a_][sel].mean()), 2), 'second', round(float(c[w.i, 1, 3 + b_][sel].mean()), 2), '| understood: first', round(float(ok1[sel].float().mean()), 2), 'second', round(float(ok2[sel].float().mean()), 2), 'both', round(float((ok1 & ok2)[sel].float().mean()), 2), flush=True)
