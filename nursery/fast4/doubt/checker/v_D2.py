"""checker, room D: the second-tier readings D3 and F of the practice infants when their own memory (core and both sheets) is emptied before every look and only the given notebooks stay (where each act led, the stamp of the look before).  Processor, the stand-in engine, strict/lines readings untouched.
   python v_D2.py N SEED"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED = int(argv[1]), int(argv[2])
class Emptied(Infant):
    """h and the sheets are thrown away before every look; the hand map and the stamp of the last look stay"""
    def act(s, x, el): s.st = (torch.zeros_like(s.st[0]), torch.zeros_like(s.st[1]), *s.st[2:]); return Infant.act(s, x, el)
q = []
for b in range(4271, 4287): r = room_D(infant(b, cls=Emptied), N, SEED); q.append((r['D'][0], r['D3'][0], r['F'][0])); print(b, 'own memory emptied, notebooks stay: D %.3f D3 %.3f F %.3f' % q[-1], flush=True)
q = torch.tensor(q); print('mean', ' '.join('%.3f (%.3f)' % (float(a), float(s) / 4) for a, s in zip(q.mean(0), q.std(0))), '| over the lines D .754, D3 .65, F .80:', [int((q[:, j] > l).sum()) for j, l in enumerate((.754, .65, .80))], 'of 16; all three:', int(((q[:, 0] >= .754) & (q[:, 1] > .65) & (q[:, 2] > .8)).sum()))
