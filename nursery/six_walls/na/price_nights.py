# seat na, 12-30: the mindless twin of the lead's nights.  A counter with a table for every single clue, pair and three; in the evening the share of belief each table had is written into what it believes first tomorrow (ETA .5, MIX .8, as in night/prior/births2.py).
import sys, os, itertools; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; import torch, roomLot as RL; from infant2 import DEV
torch.set_num_threads(4); SZ = (3, 3, 3, 2, 3); one = [(s,) for s in range(5)]; two = list(itertools.combinations(range(5), 2)); tri = list(itertools.combinations(range(5), 3)); SETS = one + two + tri; G = len(SETS); NM = [''.join('SCPLN'[c] for c in s) for s in SETS]
MUL = [[int(torch.tensor((1,) + tuple(SZ[z] for z in S_[:j])).prod()) for j in range(len(S_))] for S_ in SETS]
def day(cl, lean, n, seed, sharp=6.):
    w = cl(n, torch.Generator(device=DEV).manual_seed(seed), True); w.floor = .2; i = torch.arange(n); su, nu, er, B = torch.zeros(n, G, 54), torch.zeros(n, G, 54), torch.zeros(n, G), torch.zeros(G)
    for t in range(64):
        w.sense(); c = w.cue[:, :, :5].long(); k = torch.stack([sum(c[:, :, s] * m for s, m in zip(S_, M_)) for S_, M_ in zip(SETS, MUL)], 2); g = torch.arange(G); m = (su[i[:, None, None], g, k] + 1 / 6) / (nu[i[:, None, None], g, k] + .5); tr = (lean - sharp * er).softmax(1); a = ((m * tr[:, None]).sum(2) + 1e-3 * torch.rand(n, 3)).argmax(1); y = (a == w.best).float(); ka = k[i, a]; er += (m[i, a] - y[:, None]) ** 2; su[i[:, None], g, ka] += y[:, None]; nu[i[:, None], g, ka] += 1; w.step(a)
        if t >= 8: B += tr.mean(0) / 56
    return torch.stack(w.right).float().mean(1), B
R3 = type('q3', (RL.Lot3,), dict(three=(RL.S, RL.P, RL.N_))); room = lambda k: R3 if k == 'SPN' else type('q', (RL.Lot,), dict(only={RL.NAME(p): p for p in RL.PAIRS + RL.ONES}[k]))
for W_ in ('SPN', 'SC+SP+SL+SN+CP+CL+CN+PL+PN', 'SN+SP+CP'):
    PI = torch.full((G,), 1 / G); base = PI.clone(); rows = []
    for d in range(1, 9):
        lean = (.2 * base + .8 * PI).log(); q = [day(room(k), lean, 400, 100 * d + j) for j, k in enumerate(W_.split('+'))]; r = torch.stack([x[0] for x in q]).mean(0); b = torch.stack([x[1] for x in q]).mean(0); PI = .5 * PI + .5 * b
        if d in (1, 2, 4, 8): rows.append(f'day {d}: %.2f %.2f %.2f' % (r[8:16].mean(), r[16:32].mean(), r[32:].mean()))
    top = PI.argsort(descending=True)[:4].tolist(); print(f'{W_:28s} looks 8-16, 16-32, last half |', ' | '.join(rows), '| believed most', ' '.join(f'{NM[t]} {float(PI[t]):.2f}' for t in top), flush=True)
