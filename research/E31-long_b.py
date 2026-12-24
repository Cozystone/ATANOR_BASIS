"""The ruler fixed at 17:31 for the infants of broad.py: five rooms where only the sound matters. One uncut life of 256 beats (last quarter), 64 beats, and 64 beats with the sound standing still. Also old and lamp rooms, to see what was paid.
net ears (ears.py): seeds 301.. ask one question, 1301.. both. Added 18:30: crossed hands apart, and a body nobody ever had: hands crossed only while the lamp is on.
python long_b.py NET SEEDS [snapshot update, or end]"""
import os, sys; net, seeds, at = sys.argv[1], sys.argv[2].split(','), sys.argv[3] if len(sys.argv) > 3 else 'end'; home = sys.argv[4] if len(sys.argv) > 4 else 'U'; sys.argv = ['x', 'none']
import torch, laws as Lw, infant2 as I, flock as F
if net == 'ears': import ears as Bd
elif net == 'cells': import cells as Bd
else: import broad as Bd
from infant2 import DEV
FROM = os.environ.get('FROM', net)      # FROM=wide: brains reared with another organ, given this one (a look inside, not a being of its own)
load = lambda s: (lambda q: Bd.adopt({k: v.cpu() for k, v in q.items()}, int(s) + 1000 * int(os.environ.get('ASKS2', 0))) if FROM != net else q)(torch.load(f'out/inffull{FROM}-{FROM}_{home}_{s}.pt' if at == 'end' else f'out/snap/full{FROM}_{home}_{s}_u{at}.pt', weights_only=True, map_location=DEV)); sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float().to(DEV) for q in sd]) for k in sd[0] if k != 'eye'}; M, n = len(seeds), 256
if os.environ.get('KEEP1') == '1': p['gate.weight'][:, 1] = 0; p['gate.bias'][:, 1] = 20.; print('NOT ALLOWED TO FADE (a look inside, not a being of its own)')
if os.environ.get('MUTE') == '1': h0 = Bd.heads; Bd.heads = lambda p_, look, sound, y, q, M_: h0(p_, look, sound, y, q * 0, M_); print('MEMORY ALONE SILENT (what is recalled never reaches the wishes; the core lives on)')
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
f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist()); mean = lambda q: torch.stack(q).mean(0)
S = Lw.GROUPS['SOUND'].values(); long_ = [run(f, 256) for f in S]; hush = mean([run(f, 64, True)[:, 24:].mean(1) for f in S])
print(f'{net}{" in brains of " + FROM if FROM != net else ""} {",".join(seeds)} at {at} | SOUND five rooms: beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in long_]))} | hushed {f2(hush)} | LAST QUARTER OF 256 {f2(mean([x[:, 192:].mean(1) for x in long_]))}', flush=True)
for g_ in ('OLD', 'LAMP', 'NEW'): r = [run(f, 256) for f in Lw.GROUPS[g_].values()]; print(f'   {g_:5s} beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
for k in ('place_once_X', 'lamp_look_often'): x = run(Lw.GROUPS['OLD'][k], 256); print(f'   {k:16s} beats 24-64 {f2(x[:, 24:64].mean(1))} | last quarter {f2(x[:, 192:].mean(1))}', flush=True)
for k, x in zip(Lw.GROUPS['SOUND'], long_): print(f'   {k:16s} last quarter {f2(x[:, 192:].mean(1))}', flush=True)
X = [k for g_ in ('OLD', 'LAMP', 'SOUND') for k in Lw.GROUPS[g_] if k.endswith('_X')]; r = [run({**Lw.GROUPS['OLD'], **Lw.GROUPS['LAMP'], **Lw.GROUPS['SOUND']}[k], 256) for k in X]; print(f'   CROSSED HANDS ({len(X)} rooms) beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
r = [run(f, 256, False, True) for k, f in {**Lw.GROUPS['OLD'], **Lw.GROUPS['LAMP'], **Lw.GROUPS['SOUND']}.items() if f['cross'] == 0 and f['turn'] == 0]; print(f'   A BODY NEVER HAD, hands crossed only while the lamp is on ({len(r)} rooms) beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter of 256 {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)

r = [run(f, 256, True) for f in S]; print(f'   SOUND HUSHED, the same 256 beats: beats 24-64 {f2(mean([x[:, 24:64].mean(1) for x in r]))} | last quarter {f2(mean([x[:, 192:].mean(1) for x in r]))}', flush=True)
