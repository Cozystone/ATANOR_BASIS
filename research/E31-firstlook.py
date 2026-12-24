"""the fair ruler for 'carries over to things never seen': in rooms where three new things come every fourth beat, is the right one taken at the FIRST beat they stand there (chance .33 for a thing), when nothing of them was tried yet"""
from base import *
n = int(ARGS[0]) if ARGS else 128; S = [301, 302, 303, 304]; I.Base.floor = .2; R = {'measure': dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0), 'two_measures': Lw.NEW['two_measures'], 'odd_one': Lw.NEW['odd_one']}; f = lambda x: ' '.join(f'{float(v):.2f}' for v in x); t0 = time.time()
for net in ('cells', 'wide', 'corr'):
    p = stack(S, 1960, net)
    for k, d in R.items():
        Z = (C if net == 'cells' else Bd).live(net, p, [{'x': n}] * 4, G(31), act=False, worlds=Lw.room('r', **d), **(dict(carry=False) if net == 'cells' else {})); ok = Z[9].mean(2); late = ok[:, 24:].view(4, 10, 4).mean(1); touch = (Z[4][:, 24::4] < 3).float().mean((1, 2)); print(f'{net:5s} {k:13s} beats 24-63, births 301-304 | all beats {f(late.mean(1))} | 1st beat of new things {f(late[:, 0])} | 2nd {f(late[:, 1])} | 3rd {f(late[:, 2])} | 4th {f(late[:, 3])} | touches at the 1st {f(touch)}', flush=True)
print('seconds', round(time.time() - t0))
