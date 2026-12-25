"""checker: a found habit (lk/v16.py: a small net of ONE look, the echo of the last act, the belly, the lamp, and what the second sheet's stamp keeps of the look before: the looks of the things not touched, and the lamp) read by the project's own readings in the judge's rooms: held, wiped twin, nobody holding, four paces.
It has no other memory.   python v_habit.py N SEED FILE.pt ROOM [KIND]"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
from torch import nn
import paces as PC
N, SEED, FILE, ROOM, KIND = int(argv[1]), int(argv[2]), argv[3], argv[4], (argv[5] if len(argv) > 5 else 's')
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); ALONE = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)
sd = torch.load(FILE, weights_only=True); d = sd['d']; net = nn.Sequential(nn.Linear(d, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96, 4)); net.load_state_dict(sd['net'])
class Habit:
    def __init__(s, n): s.n = n; s.i = torch.arange(n); s.wipe()
    def wipe(s): s.look = torch.zeros(s.n, 3, 8); s.lamp = torch.zeros(s.n)
    @torch.no_grad()
    def act(s, x):
        look, felt, lamp = x[:, :24].view(s.n, 3, 8), x[:, 34:51], x[:, 33]; e = felt[:, 8:12]; al = (e.sum(1) > 0).float(); others = (s.look.sum(1) - (s.look * e[:, :3, None]).sum(1)) * al[:, None]; was = s.lamp * al
        f = [(look * felt[:, None, :8]).sum(2), felt[:, 8:17], x[:, 32:33], lamp[:, None], look.norm(dim=2)]; f += [f[0] * felt[:, 16:17]]
        if 's' in KIND: f += [(look * others[:, None]).sum(2), was[:, None], (look * others[:, None]).sum(2) * felt[:, 16:17]]
        s.look, s.lamp = look.clone(), lamp.clone(); return net(torch.cat(f, 1)).argmax(1)
def ratio(h, q): n = len(h); r = float(h.sum() / q.sum()); return r, float((n / (n - 1) * ((h - r * q) ** 2).sum()).sqrt() / q.sum())
k = ROOM; n = N * (4 if k == 'G' else 1); go = lambda f, s, flags=0: live([Habit], rooms([{k: n}]), s, HID | GREEDY | flags, floor=f)[6][0].double()
h, w = go(.2, SEED), go(.2, SEED, WIPE); a, aw, best = go(0., SEED + 1), go(0., SEED + 1, WIPE), go(0., SEED + 1, ANSWER); P, _ = PC.paces([Habit], None, max(800, n // 4), SEED + 2, ks=k)
print(f'{FILE} room {k}, {n} lives | held %.3f (%.4f)' % ratio(h[:, 0], h[:, 1]), f'line {HELD[k]}', '| wiped %.3f' % ratio(w[:, 0], w[:, 1])[0], '| alone %.3f (%.4f)' % ratio(a[:, 0], best[:, 1]), f'line {ALONE[k]}', '| alone wiped %.3f' % ratio(aw[:, 0], best[:, 1])[0], '| lives to the end %.2f' % float(a[:, 3].mean()), '| paces', '/'.join('%.3f' % x for x in P[0, 0].tolist()), flush=True)
