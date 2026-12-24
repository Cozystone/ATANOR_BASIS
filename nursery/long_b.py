"""The ruler fixed at 17:31 for the infants of broad.py: five rooms where only the sound matters. One uncut life of 256 beats (last quarter), 64 beats, and 64 beats with the sound standing still. Also old and lamp rooms, to see what was paid.
net ears (ears.py): seeds 301.. ask one question, 1301.. both. Added 18:30: crossed hands apart, and a body nobody ever had: hands crossed only while the lamp is on.
python long_b.py NET SEEDS [snapshot update, or end]"""
import os, sys; net, seeds, at = sys.argv[1], sys.argv[2].split(','), sys.argv[3] if len(sys.argv) > 3 else 'end'; home = sys.argv[4] if len(sys.argv) > 4 else 'U'; sys.argv = ['x', 'none']
import torch, laws as Lw, infant2 as I, flock as F
from infant2 import DEV
from who import who, f3
Bd, p, note = who(net, seeds, at, home); M, n = len(seeds), 256
PAIR = torch.tensor([1, 0, 2, 3], device=DEV); SAME = torch.arange(4, device=DEV)
def world(f, hush, odd=False):
    class R(Lw.WL):
        fixed = f
        def sense(s):
            super().sense(); s.sound = s.tone[:, 0] if hush else s.sound
            if odd: s.wire = torch.where(s.lamp[:, None] > .5, PAIR, SAME)
    return R
def run(f, beats, hush=False, odd=False):
    I.Base.floor = .2; g = torch.Generator(device=DEV).manual_seed(777); Z = Bd.live(net, p, [{'x': n}] * M, g, True, beats=beats, worlds=world(f, hush, odd)); I.Base.floor = 0.; return Z[9].mean(2)      # M x beats
f2 = f3; mean = lambda q: torch.stack(q).mean(0)
S = Lw.GROUPS['SOUND'].values(); long_ = [run(f, 256) for f in S]; hush = mean([run(f, 64, True)[:, 24:].mean(1) for f in S])
print(f'{net} {",".join(seeds)} at {at}{note} | SOUND five rooms: beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in long_]))} | hushed {f2(hush)} | LAST QUARTER OF 256 {f2(mean([x[:, 192:].mean(1) for x in long_]))}', flush=True)
PLAIN = dict(OLD=.60, LAMP=.49, NEW=.62)      # what a being gets that only tries and forgets everything every fourth beat (audit of 24 December); SOUND .51
for g_ in ('OLD', 'LAMP', 'NEW'): r = [run(f, 256) for f in Lw.GROUPS[g_].values()]; print(f'   {g_:5s} beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))} (plain trying {PLAIN[g_]:.2f})', flush=True)
first = lambda x, a, b: x[:, a:b].reshape(M, -1, 4)[:, :, 0].mean(1)
for k, d in dict(measure=dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0), two_measures=Lw.NEW['two_measures'], odd_one=Lw.NEW['odd_one']).items(): x = run(d, 256); print(f'   FIRST SIGHT {k:12s} the beat at which three things never seen come up (chance .33): beats 24-64 {f2(first(x, 24, 64))} | last quarter {f2(first(x, 192, 256))}', flush=True)
for k in ('place_once_X', 'lamp_look_often'): x = run(Lw.GROUPS['OLD'][k], 256); print(f'   {k:16s} beats 24-64 {f2(x[:, 24:64].mean(1))} | last quarter {f2(x[:, 192:].mean(1))}', flush=True)
for k, x in zip(Lw.GROUPS['SOUND'], long_): print(f'   {k:16s} last quarter {f2(x[:, 192:].mean(1))}', flush=True)
X = [k for g_ in ('OLD', 'LAMP', 'SOUND') for k in Lw.GROUPS[g_] if k.endswith('_X')]; r = [run({**Lw.GROUPS['OLD'], **Lw.GROUPS['LAMP'], **Lw.GROUPS['SOUND']}[k], 256) for k in X]; print(f'   CROSSED HANDS ({len(X)} rooms) beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
r = [run(f, 256, False, True) for k, f in {**Lw.GROUPS['OLD'], **Lw.GROUPS['LAMP'], **Lw.GROUPS['SOUND']}.items() if f['cross'] == 0 and f['turn'] == 0]; print(f'   A BODY NEVER HAD, hands crossed only while the lamp is on ({len(r)} rooms) beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)

r = [run(f, 256, True) for f in S]; print(f'   SOUND HUSHED, the same 256 beats: beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
