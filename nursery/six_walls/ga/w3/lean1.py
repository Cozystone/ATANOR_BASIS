"""(12-30 08:00, seat ga) which two colours does each birth like alike, memory empty?  All pairs among eight, with every third ; belly full and low ; log-odds X - Y, mean over six orders ; and how often the third comes first."""
import os, sys, itertools; os.environ.update(CUDA_VISIBLE_DEVICES='-1', CPU='1'); D_ = 'WORK/'; os.chdir(D_ + 'nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import torch, plain_5 as J, eye8; torch.set_num_threads(3); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load(D_ + 'maker/life_now.pt', map_location='cpu', weights_only=False)
NAMES = 'red blue yellow green violet white cyan orange'.split(); PAL = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1], [.1, .8, .2], [.7, .2, .9], [.95, .95, .95], [.1, .8, .9], [1., .5, .1]])); PM = torch.tensor(list(itertools.permutations(range(3)))); TR = torch.tensor(list(itertools.combinations(range(8), 3)))
for B in ('home', '4283', '4284', '4285'):
    P = J.load([Z['brain'] if B == 'home' else f'out/snap/one5_yIL892ADGHKNPRJm_{B}_u300.pt']); R = {}
    for bl in (1., .3):
        k = TR[:, PM].reshape(-1, 3); n = len(k); st = J.fresh(1, n, opts=OP); lg = J.beat(P, PAL[k][None].float(), torch.full((1, n), bl), torch.zeros(1, n), torch.zeros(1, n, 8), torch.zeros(1, n, 17), st, OP)[0].reshape(n, 4); lp = lg[:, :3].log_softmax(1).view(len(TR), 6, 3); kk = k.view(len(TR), 6, 3)
        for t in range(len(TR)):
            for a, b, c in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                x, y, z = (int(TR[t, q]) for q in (a, b, c)); g = lambda c_: torch.stack([lp[t, o][kk[t, o] == c_][0] for o in range(6)]); d = g(x) - g(y); R[bl, x, y, z] = (float(d.mean()), float(d.abs().max()), float((g(z) > torch.maximum(g(x), g(y))).float().mean()))
    S = sorted(((max(abs(R[1., x, y, z][0]), abs(R[.3, x, y, z][0])), x, y, z) for (bl, x, y, z) in R if bl == 1.)); print(f'{B}: ' + ' | '.join(f"{NAMES[x]}-{NAMES[y]} (+{NAMES[z]}) full {R[1., x, y, z][0]:+.2f} low {R[.3, x, y, z][0]:+.2f} largest {R[1., x, y, z][1]:.1f} third first {R[1., x, y, z][2]:.2f}" for _, x, y, z in S[:10]))
    q = [(x, y, z) for x, y, z in ((0, 1, 2), (0, 2, 1), (1, 2, 0))]; print('     as at home: ' + ' | '.join(f"{NAMES[x]}-{NAMES[y]} full {R[1., x, y, z][0]:+.2f} low {R[.3, x, y, z][0]:+.2f} largest {R[1., x, y, z][1]:.1f} third first {R[1., x, y, z][2]:.2f}" for x, y, z in q))
