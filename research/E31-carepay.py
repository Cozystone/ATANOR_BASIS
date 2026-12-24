"""From what harm on does looking ahead pay in room J? Worth of three ways of living as rearing counts it (change of wholeness, each beat ahead counting GAM less), at each strength of harm. At a new room harm rises from 0 to 1 over .3M lives (146 rounds of 2048), so a harm is also a time.      GAM=.95 python carepay.py"""
import torch, infant2 as I, flock as F, roomsQ
from infant2 import DEV, K
def run(way, harm, n=4000, G=.95):
    I.Base.floor = 0.; g = torch.Generator(device=DEV).manual_seed(1); w = roomsQ.WJ(n, g, False); w.harm = torch.full((n,), harm, device=DEV); w.drain = w.drain * (F.HUNGER if 'J' in F.HUNGRY else 1); R = []; k = torch.full((n,), K, device=DEV); al = torch.ones(n, device=DEV); up = 0.
    for t in range(I.L):
        w.sense(); f0 = (w.o == 0).long().argmax(1); eat = torch.where(w.know | ~w.first, w.best, torch.where(w.r(n) < .5, f0, (w.o == 1).long().argmax(1))); a = torch.where(w.hungry, eat, {'look': torch.where(w.know, k, f0), 'touch on': f0, 'never': k}[way]); r, *_ = w.step(a); R.append(r * G ** t); up += float((I.whole(w.store) * w.alive).mean()) / I.L
    return sum(R).mean().item(), up
print('harm  after lives | worth of: look once, never look, touch on')
for h in (0., .1, .2, .3, .4, .5, .6, .7, .85, 1.):
    a, b, c = (run(x, h)[0] for x in ('look', 'never', 'touch on')); print(f'{h:.2f}  {h * .3:.2f}M u{h * 146:.0f} | {a:.3f} {b:.3f} {c:.3f} | look - never {a - b:+.4f}', flush=True)
