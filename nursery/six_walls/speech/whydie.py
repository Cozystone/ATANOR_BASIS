"""Why do calls die on two-word days?   python whydie.py FILE.pt [N]"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; f = os.path.abspath(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 768; sys.argv = ['x']; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch, one as O; torch.set_num_threads(4); torch.set_grad_enabled(False); net = O.Voice().older(torch.load(f, map_location='cpu')); r2 = lambda x: round(float(x), 3)
O.One.breath = O.Two.breath = .02
for R in (O.One, O.Two):
    g = torch.Generator().manual_seed(4); Z, w = O.live(net, N, g, T=80, room=R); hl = Z['held'] & Z['list']; W = Z['v'].sum(2); arms = Z['held'].float().mean(); print(R.__name__, 'in arms', r2(arms), 'belly in arms', r2(Z['store'][Z['held']].mean()))
    for lo, hi in ((0, .2), (.2, .5), (.5, .8), (.8, 1.01)):
        m = hl & (Z['store'] >= lo) & (Z['store'] < hi); c = m & (W > 0); print(f'   belly {lo}-{hi}: share of listened looks', r2(m.sum() / hl.sum()), 'calls a look', r2((W > 0)[m].float().mean()), '| of calls:', ' ; '.join(f'{n}: share {r2(q[c].float().mean())} brings food {r2((Z["heard"] == Z["food"])[c & q].float().mean())} which {r2((Z["heard"] == -2)[c & q].float().mean())} nothing {r2((Z["heard"] == -1)[c & q].float().mean())} gain x10 {r2(10 * Z["rw"][c & q].mean())}' for n, q in (('first', (Z['v'][..., 0] > 0) & (Z['v'][..., 1] == 0)), ('second', (Z['v'][..., 0] == 0) & (Z['v'][..., 1] > 0)), ('both', W == 2))), '| silent gain', r2(10 * Z['rw'][m & (W == 0)].mean()))
