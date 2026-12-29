"""Where does the simpler mouth lose a never-named thing: the picture, or the sheet?   python limits5.py FILE.pt [N]"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 1024; sys.argv = ['x', '-']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, talker as A, pairs as Q; from torch.nn import functional as F; torch.set_num_threads(4); torch.set_grad_enabled(False); net = A.Talker(); net.load_state_dict(torch.load(f, map_location='cpu')); nrm, two = A.nrm, A.two
for way in ('new', 'old'):
    g = torch.Generator().manual_seed(88); Z, r = A.live(net, N, g, T=60, plan='exam', way=way, mute=True); sel = r.at_new & (r.heardw >= 1).all(1); a, b = r.kinds[:, 0, 0], r.kinds[:, 0, 1]; true = torch.cat([r.sh[r.i, b], r.co[r.i, a]], 1); t = 50; A_, Bb = torch.where(r.flip, 3 + b, a), torch.where(r.flip, a, 3 + b)
    c = {k: Z[k][:t + 1] for k in ('x', 'snd', 'on', 'fl', 'tch')}; z, _ = net.cell(c['x'], torch.zeros(1, N, A.HZ)); firm = net.firm(z, c['on'], c['tch']); k = nrm(torch.tanh(net.key(c['fl']))) * c['tch'][..., None]; pic = Z['pic'][t]
    def say(query, k=k, firm=firm, key=lambda x: nrm(torch.tanh(net.key(x))), throat=net.throat, keep=net.keep.sigmoid()):
        S = torch.zeros(N, 16, k.shape[2])
        for q in range(t + 1): S = S * keep + ((c['snd'][q] - (S @ k[q][..., None])[..., 0]) * firm[q][:, None])[..., None] * k[q][:, None]
        m = two((S @ key(query)[..., None])[..., 0]); m = throat(m) if throat else m; cc = torch.einsum('nsd,nkd->nsk', F.normalize(m, dim=2), r.name / 1.4); bst, kk = cc.max(2); o1, o2 = (kk[:, 0] == A_) & (bst[:, 0] > .6), (kk[:, 1] == Bb) & (bst[:, 1] > .6); return 'both %.3f one %.3f none %.3f' % tuple(float(x[sel].float().mean()) for x in (o1 & o2, o1 ^ o2, ~o1 & ~o2))
    print(way, 'counted', round(float(sel.float().mean()), 2), 'picture likeness', round(float(F.cosine_similarity(pic, true)[sel].mean()), 3)); print('   learnt key: by the picture ', say(pic)); print('   learnt key: by the true look', say(true))
    # her picture put on the nearest of the three things in view (what looking would give)
    cand = torch.stack([torch.cat([r.sh[r.i, r.kinds[:, j, 1]], r.co[r.i, r.kinds[:, j, 0]]], 1) for j in range(r.kinds.shape[1])], 1); near = F.cosine_similarity(pic[:, None], cand, dim=2).argmax(1); print('   the picture is nearest to the food among the things she knows:', round(float((near == 0)[sel].float().mean()), 3))
    bare = lambda x: nrm(x); kb = nrm(c['fl']) * c['tch'][..., None]
    for g_ in (.15, .3, .5): fb = torch.full_like(firm, g_) * c['on']; print('   bare look as key, firmness', g_, ': by the picture', say(pic, kb, fb, bare, None, .995), '| by the true look', say(true, kb, fb, bare, None, .995))
    named = r.heardw if hasattr(r, 'heardw') else None; print('   times each of her two words was heard', [round(float(x), 1) for x in named[sel].float().mean(0)])
