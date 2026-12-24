"""One life that is never cut (first draft of the exam of link five, 12-24 18:35). A being with one body walks through ROOMS rooms, BT beats in each, no reset, no weight ever changes; then it comes home to the first room.
Every room is of a kind it never lived (home U: the sound never mattered): which thing is good depends on the sound, by look or by place, or on lamp and sound together. Every room has its own things and its own two sounds.
Read: how it climbs in every room, whether the last room is learnt as well as the first, what is left of the first room when it comes home, against a room never seen at the same moment.
python onelife.py NET SEEDS AT ROOMS BT [HOME]        env KINDS=new|lived  WIPE=1 (memory and state emptied at every beat: floor)  N lives a birth"""
import os, sys; net, seeds, at, R, BT = sys.argv[1], sys.argv[2].split(','), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); home = sys.argv[6] if len(sys.argv) > 6 else 'U'; sys.argv = ['x', 'none']
import torch, laws as Lw, infant2 as I, flock as F
if net == 'ears': import ears as Bd
elif net == 'cells': import cells as Bd
else: import broad as Bd
from infant2 import DEV
import day; from day import Day, KIND, OLDK; day.R, day.BT = R, BT
if os.environ.get('KIND1'): KIND = day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
FROM = os.environ.get('FROM', net)      # FROM=wide: brains reared with another organ, given this one (a look inside, not a being of its own)
load = lambda s: (lambda q: Bd.adopt({k: v.cpu() for k, v in q.items()}, int(s) + 1000 * int(os.environ.get('ASKS2', 0))) if FROM != net else q)(torch.load(f'out/inffull{FROM}-{FROM}_{home}_{s}.pt' if at == 'end' else f'out/snap/full{FROM}_{home}_{s}_u{at}.pt', weights_only=True, map_location=DEV)); sd = [load(s) for s in seeds]; p = {k: torch.stack([q[k].float().to(DEV) for q in sd]) for k in sd[0] if k != 'eye'}; M, n = len(seeds), int(os.environ.get('N', 96))
if os.environ.get('KEEP1') == '1': p['gate.weight'][:, 1] = 0; p['gate.bias'][:, 1] = 20.      # a look inside, not a being of its own: the memory may not fade
if os.environ.get('MUTE') == '1': h0 = Bd.heads; Bd.heads = lambda p_, look, sound, y, q, M_: h0(p_, look, sound, y, q * 0, M_); print('MEMORY ALONE SILENT (what is recalled never reaches the wishes; the core lives on)')
I.Base.floor = .2; g = torch.Generator(device=DEV).manual_seed(4242); T = R * BT + 64; ok = Bd.live(net, p, [{'x': n}] * M, g, False, beats=T, worlds=Day, reset=os.environ.get('WIPE') == '1')[9].mean(2)      # M x T
f2 = lambda x: ' '.join(f'{v:.2f}' for v in x.tolist()); m = lambda a, b: ok[:, a:b].mean(1)
print(f'{net}{" in brains of " + FROM if FROM != net else ""} at {at}, births {",".join(seeds)} | {"kinds it lived" if KIND is OLDK else "kinds it never lived"}{" NOT ALLOWED TO FADE" if os.environ.get("KEEP1") == "1" else ""}{" WIPED" if os.environ.get("WIPE") == "1" else ""} | {R} rooms of {BT} beats in one uncut life ({T} beats)', flush=True)
for r in range(R): a = r * BT; print(f'   room {r + 1}: beats 1-8 {f2(m(a, a + 8))} | 9-24 {f2(m(a + 8, a + 24))} | last quarter {f2(m(a + BT * 3 // 4, a + BT))}', flush=True)
a = R * BT; q4 = lambda q, x, y: torch.stack([m(r * BT + x, r * BT + y) for r in range(q * R // 4, (q + 1) * R // 4)]).mean(0)
if R >= 8: print('   FIRST 24 BEATS OF A ROOM, by quarter of life: ' + ' | '.join(f2(q4(q, 0, 24)) for q in range(4)) + '\n   last quarter of a room, by quarter of life:   ' + ' | '.join(f2(q4(q, BT * 3 // 4, BT)) for q in range(4)), flush=True)
a = R * BT; print(f'   HOME AGAIN: beats 1-8 {f2(m(a, a + 8))} | 9-24 {f2(m(a + 8, a + 24))}\n   a room never seen, right after: beats 1-8 {f2(m(a + 32, a + 40))} | 9-24 {f2(m(a + 40, a + 56))}', flush=True)
