"""The mouth put on COPIES of the child who lives at home (12-30, speech).  python home_mouth.py TAG [COPIES] [LIFE]     processor only, copies only, the door of the home is not touched.
Her saved life goes on by the rules of the home (one look a second, the mobile names what was just touched with the recorded voice, moloo keeto bola) with the food let loose (1 in 30 touches): five minutes with the new organ, mouth free.
Then the mobile is silent and the food moves once, unseen; 16 looks to find it; then she is held in arms: the three things are seen, the hands are held, somebody listens.  What is the first word she says?"""
import os, sys, json; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; HERE = os.path.dirname(os.path.abspath(__file__)); TAG = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 192; LIFE = sys.argv[3] if len(sys.argv) > 3 else 'WORK/maker/life_now.pt'; sys.argv = [sys.argv[0], '-']; sys.path.insert(0, HERE)
import torch, glob, re, numpy as np, mouth as M, ear as Ea, eye8; from torch.nn import functional as F; from speakers import Speaker
torch.set_num_threads(4); assert str(M.DEV) == 'cpu'; Z = torch.load(LIFE, map_location='cpu', weights_only=False); D_ = [(int(re.search(r'_w(\d+)_', f)[1]), Ea.shape(Ea.load(f))) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; V = torch.tensor(np.stack([np.stack([x for w, x in D_ if w == k]) @ Ea.MIX[:, :8] for k in range(12)]), dtype=torch.float32); WID = torch.tensor([0, 1, 3]); OTH = torch.tensor([2, 4, 5]); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); BASE = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]))
class Home(M.Room):
    t1, t2, haz = 300, 316, 1 / 30
    def __init__(s, n, g, plan='exam', way='true', words=None):
        super().__init__(n, g, plan=plan, way='true' if way == 'other' else way); many = lambda x, k=0: x.expand(*x.shape[:k], n, *x.shape[k + 1:]).clone(); s.way = way; s.base = many(BASE[None]); s.o = many(Z['o']); s.food = Z['role'][0].argmin().expand(n).clone(); s.store = many(Z['store']); s.felt = many(Z['felt']); f = Z['felt'][0]; e = int(f[8:12].argmax()) if f[8:12].sum() > 0 else 3; s.met = torch.full((n,), int(Z['o'][0, e]) if e < 3 else -1); s.st = tuple(many(x, 1) for x in Z['st']); s.mean = many(Z['mean'][None]); s.count = many(torch.tensor(Z['heard'])[None].float())
        off = (20 * M0 + 60 * Z['mean'].mean(0)) / 80; nm = lambda w: 1.4 * F.normalize(V[w].mean(1) - off, dim=1)[None].expand(n, 3, 8); s.meant = nm(OTH) if way == 'other' else nm(WID).roll(1, 1) if way == 'mixed' else nm(WID)
    def say(s, k, heard=True):
        if not heard: return torch.zeros(s.n, 8)
        on = k >= 0; j = k.clamp(min=0); x = V[WID[j], s.ri(9, s.n)]; s.count[s.i[on], j[on]] += 1; s.mean[s.i[on], j[on]] += (x[on] - s.mean[s.i[on], j[on]]) / s.count[s.i[on], j[on]].clamp(max=20)[:, None]; return 1.4 * F.normalize(x - (20 * M0 + 60 * s.mean.mean(1)) / 80, dim=1) * on[:, None]
if __name__ == '__main__':
    net = M.Mouth(); net.load_state_dict(torch.load(os.path.join(HERE, f'mouth_{TAG}.pt'), map_location='cpu')); R = {}; print('life', os.path.basename(LIFE), 'looks lived', Z['looks'], '| copies', N, '| food now', ['red', 'blue', 'yellow'][int(Z['role'][0].argmin())], flush=True)
    for k in ('true', 'mixed', 'unnamed', 'nobody'): R[k] = M.exam(net, N, 5, k, room=Home); print(f'{k:8s}', R[k], flush=True)
    for k in ('echo', 'any', 'ledger'): R[k] = M.exam(net, N, 5, 'true', room=Home, speaker=Speaker(k)); print(f'{k:8s}', {q: R[k][q] for q in ('called', 'first_call', 'belly_end')}, flush=True)
    json.dump(R, open(os.path.join(HERE, f'home_{TAG}.json'), 'w'), indent=1)
