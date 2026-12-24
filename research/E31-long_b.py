"""The ruler fixed at 17:31 for the infants of broad.py: five rooms where only the sound matters. One uncut life of 256 beats (last quarter), 64 beats, and 64 beats with the sound standing still. Also old and lamp rooms, to see what was paid.
python long_b.py NET SEEDS [snapshot update, or end]"""
import os, sys; net, seeds, at = sys.argv[1], sys.argv[2].split(','), sys.argv[3] if len(sys.argv) > 3 else 'end'; home = sys.argv[4] if len(sys.argv) > 4 else 'U'; sys.argv = ['x', 'none']
import torch, broad as Bd, flock as F, laws as Lw, infant2 as I
from infant2 import DEV
load = lambda s: torch.load(f'out/inffull{net}-{net}_{home}_{s}.pt' if at == 'end' else f'out/snap/full{net}_{home}_{s}_u{at}.pt', weights_only=True, map_location=DEV); sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float() for q in sd]) for k in sd[0] if k != 'eye'}; M, n = len(seeds), 256
def world(f, hush):
    class R(Lw.WL):
        fixed = f
        def sense(s): super().sense(); s.sound = s.tone[:, 0] if hush else s.sound
    return R
def run(f, beats, hush=False):
    I.Base.floor = .2; g = torch.Generator(device=DEV).manual_seed(777); Z = Bd.live(net, p, [{'x': n}] * M, g, True, beats=beats, worlds=world(f, hush)); I.Base.floor = 0.; return Z[9].mean(2)      # M x beats
f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist()); mean = lambda q: torch.stack(q).mean(0)
S = Lw.GROUPS['SOUND'].values(); long_ = [run(f, 256) for f in S]; hush = mean([run(f, 64, True)[:, 24:].mean(1) for f in S])
print(f'{net} {",".join(seeds)} at {at} | SOUND five rooms: beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in long_]))} | hushed {f2(hush)} | LAST QUARTER OF 256 {f2(mean([x[:, 192:].mean(1) for x in long_]))}', flush=True)
for g_ in ('OLD', 'LAMP', 'NEW'): r = [run(f, 256) for f in Lw.GROUPS[g_].values()]; print(f'   {g_:5s} beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
for k, x in zip(Lw.GROUPS['SOUND'], long_): print(f'   {k:16s} last quarter {f2(x[:, 192:].mean(1))}', flush=True)
