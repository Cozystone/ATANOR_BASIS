# room A, the first beats: what follows a hurt, a nothing, a food?   python tmp/g3lead/early.py AGE N BIRTHS
import sys; sys.path.insert(0, 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/fast'); age, n, births = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); sys.argv = sys.argv[:1]
import torch
from engine import *
th = load([f'out/snap/g3b_ADGHKNPR_{b}_u{age}.pt' for b in births]); M = len(births); op = torch.full((M,), 3, dtype=torch.int32, device=DEV)
go = lambda fl=0: live(th, rooms([{'A': n}] * M), 4713, HID | GREEDY | RECORD | fl, floor=0., opts=op)
X, a, LP, V_, R, mk, end, hand = go(); T = 64; al = (mk & 1) > 0; s = X[..., 32]; L_ = X[..., :24].reshape(M, T, n, 3, 8); act = a.long(); base = L_[:, 0]      # the three things of the life, as they lay at beat 0
who = ((L_[:, :, :, :, None] - base[:, None, :, None]).abs().sum(5) < 1e-4).float().argmax(4)      # which thing lies at each place
tch = torch.gather(torch.cat([who, torch.full_like(who[..., :1], 9)], 3), 3, act[..., None])[..., 0]; d = torch.zeros_like(s); d[:, :-1] = s[:, 1:] - s[:, :-1] + .05; out = torch.where(d > .07, 1, torch.where(d < -.07, -1, 0)); out[:, :-1][s[:, 1:] > .999] = 1
f = lambda z, w: f'{float((z & w).float().sum() / w.float().sum().clamp(min=1)):.2f}'
print('beat   alive | pays nothing hurts |  after a hurt: same thing, same place | after nothing: same thing, same place | after food: same thing, same place | tried thing count of 3 so far')
for t in range(10):
    q = al[:, t]; row = f'{t:3d}    {float(q.float().mean()):.2f}  | {f(out[:, t] == 1, q)} {f(out[:, t] == 0, q)} {f(out[:, t] == -1, q)}  |'
    if t:
        for o in (-1, 0, 1): w = q & al[:, t - 1] & (out[:, t - 1] == o) & (act[:, t - 1] < 3); row += f'   {f(tch[:, t] == tch[:, t - 1], w)} {f(act[:, t] == act[:, t - 1], w)} (rest {f(act[:, t] == 3, w)}) |'
    print(row)
w = al[:, 1] & (out[:, 0] != 1) & (act[:, 0] < 3); print('second touch pays after a first miss:', f(out[:, 1] == 1, w), '| goes to an untouched thing', f((tch[:, 1] != tch[:, 0]) & (act[:, 1] < 3), w))
w2 = al[:, 2] & (out[:, 0] != 1) & (out[:, 1] != 1) & (act[:, 0] < 3) & (act[:, 1] < 3) & (tch[:, 0] != tch[:, 1]); print('third touch after two different misses: pays', f(out[:, 2] == 1, w2), '| goes to the one thing left', f((tch[:, 2] != tch[:, 0]) & (tch[:, 2] != tch[:, 1]) & (act[:, 2] < 3), w2), '| back to the first', f(tch[:, 2] == tch[:, 0], w2), '| the second again', f(tch[:, 2] == tch[:, 1], w2))
