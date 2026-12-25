"""Coming back to every room, for grown infants (12-24 21:40; recall.py's life, lived by a real brain). R rooms of 256 beats in one uncut life, no weight ever changes; then EVERY room again, 16 beats each, in drawn order, with 4 rooms never seen in between.
Read: how often the good thing is reached in beats 1-8 and 9-16 after coming back, by how many rooms ago, against rooms never seen at the same moments.
python oneback.py NET SEEDS AT R [HOME]     env KINDS=new|lived KIND1 N and the organ's own (WAKE REST REV SLEEP DICE)"""
import os, sys, time; sys.path.insert(0, "."); net, seeds, at, R = sys.argv[1], sys.argv[2].split(','), sys.argv[3], int(sys.argv[4]); home = sys.argv[5] if len(sys.argv) > 5 else 'U'; sys.argv = ['x', 'none']; t0 = time.time(); BT, STAY, NEVER = 256, 16, 4
import torch, infant2 as I
from infant2 import DEV
from who import who, f3
import day
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
order = torch.randperm(R + NEVER, generator=torch.Generator().manual_seed(3)).tolist()
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in order for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
Bd, p, note = who(net, seeds, at, home); M, n = len(seeds), int(os.environ.get('N', 64))
I.Base.floor = .2; T = R * BT + STAY * len(order); ok = Bd.live(net, p, [{'x': n}] * M, torch.Generator(device=DEV).manual_seed(int(os.environ.get("LIFE", 4242))), False, beats=T, worlds=Long)[9].mean(2)      # M x T
f2 = f3; go = lambda r: R * BT + STAY * order.index(r); m = lambda rs, a, b: torch.stack([ok[:, go(r) + a:go(r) + b].mean(1) for r in rs]).mean(0) if len(rs) else ok[:, :1].mean(1) * float("nan"); half = lambda a, b, c, d: torch.stack([ok[:, r * BT + c:r * BT + d].mean(1) for r in range(a, b)]).mean(0)
near, mid, far = [[r for r in range(R) if a <= R - r <= b] for a, b in ((1, 3), (4, R // 2), (R // 2 + 1, R))]; nev = range(R, R + NEVER); tag = ' '.join(f'{k}={os.environ[k]}' for k in ('KINDS', 'KIND1', 'WAKE', 'REST', 'REV', 'SLEEP', 'DICE', 'MC') if k in os.environ)
print(f'{net} at {at}, births {",".join(seeds)} | {tag}{note} | {R} rooms, then all of them again | {time.time() - t0:.0f} s\n   new rooms, first 24 beats: first half {f2(half(0, R // 2, 0, 24))} | second half {f2(half(R // 2, R, 0, 24))} | end of a room, first half {f2(half(0, R // 2, 192, 256))} second {f2(half(R // 2, R, 192, 256))}\n   BACK beats 1-8: all {f2(m(range(R), 0, 8))} | 1-3 rooms ago {f2(m(near, 0, 8))} | 4-{R // 2} {f2(m(mid, 0, 8))} | older {f2(m(far, 0, 8))} | never seen {f2(m(nev, 0, 8))}\n   BACK beats 9-16: all {f2(m(range(R), 8, 16))} | never seen {f2(m(nev, 8, 16))}', flush=True)
