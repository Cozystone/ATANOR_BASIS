"""Point 3: beings that do not learn the land, read by the readings of LANDS.md and by two more.  python tricks.py LIVES_A_KIND
L lawful | EL wiped at every look | WD wiped at the doors (memory, notebook, inner state) | LL lawless (all drawn again)
new:  WN wiped at the doors but the notebook of the hands stays | LH lawless but the hands stay"""
import sys, numpy as np
from land import *
N = int(sys.argv[1]); q = np.tile(np.array(NEVER), N); n = len(q); mk = lambda law: world(q, 303, lawless=law); L, LL, LH = mk(None), mk('all'), mk('rule')
hab = lambda key=0, m=3, ctx=0, back=1: dict(sage=False, habit=(key, ctx, m, back, 0, 1)); sage = dict(crit=1, beta=.2); no = (0., 8., 0., 0., 1., 0., 0., 0.)
def mod(warm=0., fade=8., hungry=0., shy=0., tame=1., rest=0., pain=0., notice=0.): return (warm, fade, hungry, shy, tame, rest, pain, notice)
def run(kw, keep, md, cond):
    k = dict(L=keep, EL=(0, 0, 0, 0, 1), WD=(0, 0, 0, 0, 0), WF=(0, 0, 0, 1, 0), LL=keep, WN=(0, keep[1], 0, 0, 0), LH=keep)[cond]; W = dict(LL=LL, LH=LH).get(cond, L)
    w, b, _ = live(W, M=300, mv=3, keep=k, mod=md, **kw); m = w.reshape(n, 16, 8); x = m.sum(2); late = x[:, 8:].mean(1); return x[:, 0], late, m[:, 0, 0], m[:, 8:, 0].mean(1), b.mean(), x.mean(0)
se = lambda x: x.std() / n ** .5
beings = [
 ('learns the land (no trick)', sage, (1, 1, 1, 0, 0), mod()),
 ('1 nothing kept, reasons in the room', sage, (0, 0, 0, 0, 0), mod()),
 ('2 only the hands kept, reasons in the room', sage, (0, 1, 1, 0, 0), mod()),
 ('2h only the hands kept, habit same thing', hab(), (0, 1, 1, 0, 0), mod()),
 ('3 warms up: random acts .8 fading in 16 looks', sage, (0, 0, 1, 0, 0), mod(.8, 16.)),
 ('3h the same, habit same thing', hab(), (0, 0, 1, 0, 0), mod(.8, 16.)),
 ('4 hands kept + warms up', sage, (0, 1, 1, 0, 0), mod(.8, 16.)),
 ('4h hands kept + warms up, habit same thing', hab(), (0, 1, 1, 0, 0), mod(.8, 16.)),
 ('5 shy of new things: rests 3 looks, tamer at each door', sage, (0, 0, 1, 0, 0), mod(shy=1., tame=.6, rest=3)),
 ('6 hands kept + shy of new things', sage, (0, 1, 1, 0, 0), mod(shy=1., tame=.6, rest=3)),
 ('7 hungry is hasty: random acts x (1 - belly)', sage, (0, 0, 0, 0, 0), mod(hungry=1.)),
 ('8 hands kept + hungry is hasty', sage, (0, 1, 1, 0, 0), mod(hungry=1.)),
 ('9 burnt child: rests after pain above .5', sage, (0, 0, 0, 0, 0), mod(pain=.5)),
 ('10 hands kept + burnt child', sage, (0, 1, 1, 0, 0), mod(pain=.5)),
 ('11 weak feelings go unnoticed (below .8)', sage, (0, 0, 0, 0, 0), mod(notice=.8)),
 ('12 hands kept + weak feelings unnoticed', sage, (0, 1, 1, 0, 0), mod(notice=.8)),
 ('13 learns the land + weak feelings unnoticed', sage, (1, 1, 1, 0, 0), mod(notice=.8)),
]
print(n, 'lives, the six kinds never lived. W room 1 > rooms 9-16 and the fall, by condition; belly mean in brackets')
for nm, kw, keep, md in beings:
    s = f'{nm:56s}'; R = {}
    for c in ('L', 'EL', 'WD', 'LL', 'WN', 'LH'): R[c] = run(kw, keep, md, c); a, b, f1, f9, bel, _ = R[c]; s += f' | {c} {a.mean():.2f}>{b.mean():.2f} fall {(a - b).mean():+.2f}'
    d = R['LH'][1] - R['L'][1]; dn = R['WN'][1] - R['L'][1]; a, b, f1, f9, bel, prof = R['L']
    print(s + f' | +-{se(a - b):.2f} | LH-L at 9-16 {d.mean():+.2f}+-{se(d):.2f} WN-L at 9-16 {dn.mean():+.2f}+-{se(dn):.2f} | F {f1.mean():.2f}>{f9.mean():.2f}, taste {f9[q // 6 == 2].mean():.2f}+-{f9[q // 6 == 2].std() / (n / 3) ** .5:.2f} other {f9[q // 6 < 2].mean():.2f} | belly L {bel:.2f} WD {R["WD"][4]:.2f} LL {R["LL"][4]:.2f}', flush=True)
