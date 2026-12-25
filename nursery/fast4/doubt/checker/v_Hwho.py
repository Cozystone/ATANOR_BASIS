"""checker, room H: whom do the practice infants resemble, word by word: the rote being (nearest of 24 whole words, sharpness picked without the exam), or one matrix from sound to look fitted to the 24 words of childhood?  Worked out exactly over all scenes, no dice.
For every exam word and every scene of its families: does the being take the food?"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], '10', '1', 'none']
import importlib; V = importlib.import_module('v_H'); from v_H import *
f = I.QUAD[True]; he = HEARD.nonzero()[:, 0]; ex_ = (~HEARD).nonzero()[:, 0]; W = []; L = []; KD = []
for a, b, x, y in f.tolist():
    for out in range(3): keep = [[(x, b), (x, y)], [(a, y), (x, y)], [(a, y), (x, b)]][out]; W.append(a * 6 + b); L.append(torch.stack([THING[a * 6 + b]] + [THING[p * 6 + q] for p, q in keep])); KD.append(out)
W, L, KD = torch.tensor(W), torch.stack(L), torch.tensor(KD)
def cells(z): r = (z[:, 0] > z[:, 1:].amax(1)).float(); return torch.stack([torch.stack([r[(W == q) & (KD == j)].mean() for q in ex_.tolist()]) for j in range(3)])
print('words (shape, skin)            ', ' '.join(f'({int(Q[q, 0])},{int(Q[q, 1])})' for q in ex_.tolist()))
for nm, z in (('rote, sharpness 1.1', rote(W, L, 1.1, he)), ('rote, sharpness 2', rote(W, L, 2., he)), ('one matrix', line(W, L, he))): c = cells(z); print(f'{nm:32s} lowest kind  ', '  '.join(f'{x:.2f}' for x in c.amin(0).tolist()), '| mean over the words by kind', ' '.join(f'{x:.3f}' for x in c.mean(1).tolist()))
