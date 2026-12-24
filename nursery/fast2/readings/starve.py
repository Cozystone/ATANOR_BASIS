# when and how do the grown infants starve in the exam form when nobody feeds?   python tmp/g3lead/starve.py AGE N BIRTHS ROOMS
import sys; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast'); age, n, births, ks = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), sys.argv[4]; sys.argv = sys.argv[:1]
import torch
from engine import *
th = load([f'out/snap/g3b_ADGHKNPR_{b}_u{age}.pt' for b in births]); M = len(births); op = torch.full((M,), 3, dtype=torch.int32, device=DEV)
for k in ks:
    for who, fl in (('infants', 0), ('knower', ANSWER)):
        X, a, LP, V_, R, mk, end, hand = live(th, rooms([{k: n}] * M), 4711, HID | GREEDY | RECORD | fl, floor=0., opts=op); al = (mk & 1).float(); s = X[..., 32]; T = s.shape[1]; dead = 1 - al[:, -1].mean(1)
        up = torch.zeros_like(s); up[:, :-1] = (s[:, 1:] > s[:, :-1] + .05).float(); dn = torch.zeros_like(s); dn[:, :-1] = (s[:, 1:] < s[:, :-1] - .12).float(); rest = (a == 3).float()
        g = lambda x, i, j: float((x[:, i:j] * al[:, i:j]).sum() / al[:, i:j].sum().clamp(min=1)); w = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 44), (44, 63)]
        print(f'{k} {who:8s} dead at the end {float(dead.mean()):.2f} | alive after beat ' + ' '.join(f'{t}:{float(al[:, t].mean()):.2f}' for t in (8, 12, 16, 20, 28, 40, 63)) + ' | touch pays ' + ' '.join(f'{g(up, i, j):.2f}' for i, j in w) + ' | hurts ' + ' '.join(f'{g(dn, i, j):.2f}' for i, j in w) + ' | rests ' + ' '.join(f'{g(rest, i, j):.2f}' for i, j in w), flush=True)
