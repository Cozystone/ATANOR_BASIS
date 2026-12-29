"""The home piece with the one mouth against the exam's own arithmetic: the same life, the same numbers?  and does it sing the right name for what fed her (no home, no page)?"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); f = sys.argv[1]; sys.argv = ['x', 'c', '4']; sys.path.insert(0, HERE)
import home_mouth as H, torch, numpy as np; sys.argv = ['x', 'none']; import mouthpiece as Mp, ear as Ea, voice as Vo; from torch.nn import functional as F; torch.set_num_threads(3); torch.set_grad_enabled(False)
import one as O
class HomeOne(O.One, H.Home): hide = 'food'
g = torch.Generator().manual_seed(3); w = HomeOne(4, g, plan='exam'); org = [Mp.Organ(f, k) for k in range(4)]; net = org[0].net; z, S = net.born(4); FULL = [[Ea.shape(Ea.load(p)) for q, p in Mp.FS if q == k] for k in range(12)]; far = 0.
for t in range(HomeOne.t2 + 4):
    on = w.sense(); fl = w.felt[:, :8]; w.vv[:] = 0; w.yy[:] = 0; c = dict(x=O.A.sight(w.x), snd=w.snd, on=on, fl=fl, tch=(fl.abs().sum(1) > 0).float()); c['x'][:, 35:53] = 0.; _, z = net.cell(c['x'][None], z); S, _, p, m0 = net.look(S, z[0], c)
    for k in range(4):
        j = int(w.met[k]); full = FULL[[0, 1, 3][j]][t % 9] if float(on[k]) and j >= 0 else np.zeros(128); org[k].v0[:] = 0; org[k].y0[:] = 0; org[k].look1(w.felt[k], float(w.store[k]), w.snd[k, :8], full, None); far = max(far, float((org[k].P - S[1][k]).abs().max()), float((org[k].S - S[0][k]).abs().max()))
    w.step(torch.zeros(4, 2), torch.zeros(4, 16))
print('furthest apart:', round(far, 6)); V = [np.mean(FULL[q], 0) for q in (0, 1, 3)]
for k in range(4): o = org[k]; m = (o.L[0] @ Mp.M.nrm(torch.tanh(net.key(o.mind[None]))).T)[:, 0].numpy(); x = o.th.sing(m / np.linalg.norm(m)); h = Ea.shape(x); said = 'moloo keeto bola'.split()[int(np.argmax([np.dot(h, v) / np.linalg.norm(v) for v in V]))]; print('the food was', 'moloo keeto bola'.split()[int(w.food[k])], '| she would sing', said)
