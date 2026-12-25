"""critic: the reading now on the sheet ('law new at every door, hands stay' less lawful, rooms 9-16) against the same life with everything but the hands wiped at the doors.  Hands given, one plain memory sheet that never asks what land it is in, 7200 lives, belly plays no part."""
import sys; from sheet_being import *
late = lambda x: x[:, 8:].mean(1)
for how, rate, keep in (('look*signs', .6, 1.), ('look*signs', 1., 1.), ('look+place', .3, 1.), ('look', 1., 1.)):
    P_, F_, q = live(7200, 91, how, rate, keep, 'plain'); D_ = live(7200, 91, how, rate, keep, 'doors')[0]; L_ = live(7200, 92, how, rate, keep, 'newlaw')[0]; a, b = late(L_), late(P_); m = torch.isin(q, torch.tensor((12, 17)))
    print(f'{how:11s} rate {rate} never forgets | room 1 {pm(P_[:, 0])}, rooms 9-16 {pm(b)} | wiped {pm(late(D_))} | law new {pm(a)} | the sheet\'s reading {float(a.mean() - b.mean()):+.2f}+-{float((a.var() / len(a) + b.var() / len(b)) ** .5):.2f}, against wiped {pm(late(D_) - b)} | F, never lived taste lands, 9-16 {pm(F_[m][:, 8:].mean(1))}', flush=True)
