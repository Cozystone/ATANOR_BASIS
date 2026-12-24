"""Are the two rules worth being born with, or only cut to fit my own rooms? (12-24 21:30, after the founder's question: "you are not hard-coding too much, are you?")
The waking rule (WAKE .4 REST 64 TR 16) and the comeback (REV) were chosen on the four sound kinds, long stays, rooms that stay as they were. Here they are judged on lives never used in choosing them:
  lived    look | lamp-look | lamp-place | place, mixed
  hunger   which thing is good hangs on the being's own hunger (look or place)
  rhythm   eight rooms, eight visits each of only 32 beats, in drawn order
  moved    the four sound kinds, but while the being was away the good thing of every room has changed
LINES, set before any run (21:30). A rule stays only if, against the same organ without it, four wirings:
  help     names the good thing in the first 8 beats back: higher by .05 or more on the mean and higher in all four wirings, in at least two of lived, hunger, rhythm
  no harm  none of lived, hunger, rhythm lower by more than .02 on the mean; in 'moved' what it does in beats 1-16 not lower by more than .03; new rooms' first 24 beats and end not lower by more than .02
Otherwise it is thrown out. After this no further rule is added to the organ before the infants' exam.
python holdout.py WIRE TYPE     env ORG and the organ's own"""
import os, sys, time; wire, TYPE = sys.argv[1], sys.argv[2]; sys.argv = ['x', wire, 'life']; t0 = time.time()
import torch; O = __import__(os.environ.get('ORG', 'organ37')); import laws as Lw, infant2 as I, day; from infant2 import DEV
torch.manual_seed(1000 + int(wire))      # ties are broken by the same tosses every time (24 December, 22:55)
BT, STAY, NEVER, R = 256, 16, 4, 10; gen = torch.Generator().manual_seed(3); st = dict(w=None, named=[])
if TYPE == 'lived': day.KIND = day.OLDK
if TYPE == 'hunger': day.KIND = [dict(when=Lw.HUNGER, att=Lw.LOOK), dict(when=Lw.HUNGER, att=Lw.PLACE)] * 2
if TYPE == 'rhythm': BT, STAY, R, NEVER = 32, 32, 8, 4; seq = torch.cat([torch.randperm(R, generator=gen) for _ in range(8)]).tolist(); seq = [seq[0]] + [b for a, b in zip(seq, seq[1:]) if a != b]; plan = seq + [R + k for k in range(NEVER)]
else: back = torch.randperm(R + NEVER, generator=gen).tolist(); plan = None
class Long(day.Day):
    def __init__(s, n, g, hid):
        day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.moved = False
        s.plan = [s.rooms[x] for x in plan for _ in range(BT)] + [s.rooms[0]] if plan else [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in back for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
    def sense(s):
        if TYPE == 'moved' and not s.moved and s.t == R * BT: s.moved = True; [setattr(w, 'idx', (w.idx + 1) % 3) for w in s.rooms]
        super().sense()
Mem = O.Pool if getattr(O, 'POOL', 0) else O.Memory; ask0 = Mem.ask
def ask(s, u, t=None):
    a = ask0(s, u, t)
    if u.shape[1] == 3: v = a[..., 0] + 1e-6 * torch.rand(a[..., 0].shape); st['named'].append((v.argmax(1) == st['w'].w.v.argmax(1)).float())
    return a
Mem.ask = ask; I.Base.floor = .2; T = (len(plan) * BT) if plan else R * BT + STAY * len(back); ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), T, O.WIRE, sleep=True); nm = torch.stack(st['named']).mean(1); mean = lambda v: sum(v) / max(1, len(v))
if plan:
    vis = {}; first, late, does = [], [], []
    for q, x in enumerate(plan):
        k = vis.get(x, 0); vis[x] = k + 1; a = nm[q * BT:q * BT + 8].mean().item(); d = ok[q * BT:q * BT + 8].mean().item()
        if x < R and k: (first if k <= 3 else late).append(a); does.append(d)
    new1 = mean([ok[q * BT:q * BT + 24].mean().item() for q, x in enumerate(plan) if x not in plan[:q]]); end = mean([ok[q * BT + 24:q * BT + 32].mean().item() for q, x in enumerate(plan) if x < R and plan[:q].count(x) >= 4]); nev = mean([nm[q * BT:q * BT + 8].mean().item() for q, x in enumerate(plan) if x >= R]); names, d8, d16 = mean(first + late), mean(does), mean(does); extra = f'visits 2-4 {mean(first):.3f}, 5-8 {mean(late):.3f}'
else:
    at = lambda r: R * BT + STAY * back.index(r); m = lambda x, rs, a, b: mean([x[at(r) + a:at(r) + b].mean().item() for r in rs]); old, nv = range(R), range(R, R + NEVER); names, d8, d16, nev = m(nm, old, 0, 8), m(ok, old, 0, 8), m(ok, old, 0, 16), m(nm, nv, 0, 8); new1 = mean([ok[r * BT:r * BT + 24].mean().item() for r in range(R)]); end = mean([ok[r * BT + 192:r * BT + 256].mean().item() for r in range(R)]); extra = f'names 9-16 {m(nm, old, 8, 16):.3f}, does never 1-16 {m(ok, nv, 0, 16):.3f}'
tag = ' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('ORG', 'WAKE', 'REST', 'TR', 'REV', 'SPAN', 'UNIT', 'PAGE', 'NOV', 'N', 'NOISE', 'ALPHA', 'POOL', 'SPLIT'))
print(f"{TYPE} {tag} wire {wire} | names back {names:.3f} (never {nev:.3f}) | does 1-8 {d8:.3f} 1-16 {'as 1-8' if plan else format(d16, '.3f')} | new first 24 {new1:.3f} end {end:.3f} | {extra} | {time.time() - t0:.0f} s", flush=True)
