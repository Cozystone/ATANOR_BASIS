# childhood levers of rooms H and K: half words, the price of an empty grasp, a hungrier H.  The exam form must not move.   python fast/t20.py
import torch
from engine import *
th = born([1, 1, 1]); n = 4096; Z0 = torch.zeros(3, 4, dtype=torch.int32, device=DEV); f1 = Z0.clone(); f1[1, 0] = 8 << 8; f1[2, 3] = 10 << 16; hung = torch.ones(3, 9, device=DEV)
def go(k, fl, form, **q): X, a, LP, V, R, mk, end, hand = live(th, rooms([{k: n}] * 3), 7, fl, form=form, hunger=hung, **q); return X, a, R, (mk & 1) > 0
for k in 'HKG':
    for nm, fl in (('exam', RECORD | HID | GREEDY), ('lived', RECORD)):
        A, B = go(k, fl, None), go(k, fl, f1); print(k, nm, 'birth 0 / 1 / 2 the same as without the levers:', [bool(all(torch.equal(x[m], y[m]) for x, y in zip(A, B))) for m in range(3)])
X, a, R, al = go('H', RECORD, f1); snd = X[:, ::8, :, 24:32]; print('H words heard, different ones:', [len(torch.unique((snd[m].reshape(-1, 8) * 1000).round(), dim=0)) for m in range(3)], '(24 whole ones; with halves + 6 + 6)')
mag = [(snd[m] ** 2).sum(-1) for m in range(3)]; print('loudness of a word, mean', [round(float(x.mean()), 3) for x in mag])
X, a, R, al = go('K', RECORD, f1); X0, a0, R0, al0 = go('K', RECORD, None); look = X[..., :24].view(3, L, n, 3, 8); there = look.abs().sum(4) > 0
for m in (0, 2):
    e = a[m].long().clamp(max=2); wired = there[m].gather(2, e[..., None])[..., 0]; nil = (a[m] < 3) & ~wired & al[m]; real = (a[m] < 3) & wired & al[m]; rest = (a[m] == 3) & al[m]; q = X[m, :, :, 32]; mid = (q > .3) & (q < .9)
    s1 = torch.cat([q[1:], q[-1:]]); d = s1 - q; ok = mid.clone(); ok[-1] = False; print('K birth', m, 'belly after a grasp at nothing', round(float(d[nil & ok].mean()), 4), 'after a rest', round(float(d[rest & ok].mean()), 4), 'after touching the shown thing alone', round(float(d[real & ok & (X[m, :, :, 33] > 0)].mean()), 4))
