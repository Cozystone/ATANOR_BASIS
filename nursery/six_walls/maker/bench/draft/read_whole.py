import torch, numpy as np, sys      # python read_whole.py FILE names...
z = torch.load(sys.argv[1], weights_only=False); C, way = z['C'], z['way']; M = 4; n = len(way) // M; b = np.arange(len(way)) // n; names = sys.argv[2].split('|')
for w, name in enumerate(names):
    ok = np.array([sum(c['right'][(way == w) & (b == k)].sum() for c in C) for k in range(M)]); a = np.array([sum(c['asked'][(way == w) & (b == k)].sum() for c in C) for k in range(M)]); p = ok / np.maximum(a, 1); print(f'{name:32s} ' + ' '.join(f'{x:.3f}+-{(x * (1 - x) / max(1, q)) ** .5:.3f} ({int(q)})' for x, q in zip(p, a)) + f' | all {ok.sum() / max(1, a.sum()):.3f}')
