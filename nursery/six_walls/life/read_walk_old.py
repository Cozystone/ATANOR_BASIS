import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import torch; torch.set_num_threads(2); Z = torch.load(sys.argv[1], map_location='cpu', weights_only=False); N, BR = Z['lives'], Z['brains']; f3 = lambda x: '%.3f' % float(x); GR = ((0, 1), (1, 3), (3, 6), (6, 10), (10, 16), (16, 24), (24, 40)); T = Z['stay']
print('lives', N, 'stay', T, 'glasses a life', ' '.join(f3(o['shuts'].float().mean()) for o in Z['out']))
for j, o in enumerate(Z['out']):
    for b, nm in enumerate(BR):
        s_ = slice(b * N, b * N + N)
        for q, name in ((0, 'name'), (1, 'push'), (2, 'peace'), (-1, 'all')):
            m = torch.ones(N, dtype=torch.bool) if q < 0 else o['way'][s_] == q; X = o['B'][:, s_][:, m]; fi = o['first'][s_][m]; st, sh, op = o['stood'][s_][m].float(), o['shuts'][s_][m], o['opens'][s_][m]; g_ = torch.arange(40)[None]
            r = []
            for a, c in GR: k = (g_ >= a) & (g_ < c) & (g_ < sh[:, None] - 1); r.append('%.0f' % float(st[k].mean()) if k.sum() > 5 else '-')
            print(f"{nm:6s} house {j + 1} {name:6s} | {' '.join(f3(x.mean()) for x in X)} (+-{f3(X[-1].std() / m.sum() ** .5)}) | words {f3(o['sp'][0, s_][m].mean())} {f3(o['sp'][-1, s_][m].mean())} | at a glass {f3(o['sc'][0, s_][m].mean() / o['on'][0, s_][m].mean())} {f3(o['sc'][-1, s_][m].mean() / o['on'][-1, s_][m].mean())} | under a glass {f3(o['on'][0, s_][m].mean())} {f3(o['on'][-1, s_][m].mean())} | first opened {float(torch.where(fi < 0, T, fi).float().median()):.0f} | glasses {float(sh.float().mean()):.0f}, opened by the law {float(op.float().sum() / sh.sum()):.2f} | stood (1, 2-3, 4-6, 7-10, 11-16, 17-24, 25-40) {' '.join(r)} | n {int(m.sum())}")
