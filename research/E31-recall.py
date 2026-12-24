"""The ruler for coming back (12-24 20:30). Untrained memory, scripted reader. A being lives R rooms of 256 beats and then visits EVERY one of them again, 16 beats each, in drawn order, with 4 rooms never seen in between.
Two readings of the first 8 beats: what it does (the scripted reader also likes the unknown), and what its memory alone would name (value only). longlife.py had 24 lives and 6 returns a life: too few to tell .03 apart.
python recall.py WIRE R     env ORG KIND1 N and the organ's own"""
import os, sys, time; wire, R = sys.argv[1], int(sys.argv[2]); BT, STAY, NEVER = 256, 16, 4; sys.argv = ['x', wire, 'life']; t0 = time.time()
import torch; O = __import__(os.environ.get('ORG', 'organ28')); import laws as Lw, infant2 as I, day; from infant2 import DEV
torch.manual_seed(1000 + int(wire))      # ties are broken by the same tosses every time (24 December, 22:55)
if os.environ.get('KIND1'): day.KIND = [(day.NEWK + [dict(when=Lw.AFTER, att=Lw.LOOK), dict(when=Lw.AFTER, att=Lw.PLACE)])[int(os.environ['KIND1'])]] * 4
order = torch.randperm(R + NEVER, generator=torch.Generator().manual_seed(3)).tolist(); st = dict(t=0, w=None, named=[])
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in order for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
ask0, takes_t = O.Memory.ask, 't' in O.Memory.ask.__code__.co_varnames[:O.Memory.ask.__code__.co_argcount]
def ask(s, u, t=None):
    a = ask0(s, u, t) if takes_t else ask0(s, u)
    if u.shape[1] == 3: v = a[..., 0] + 1e-6 * torch.rand(a[..., 0].shape); st['named'].append((v.argmax(1) == st['w'].w.v.argmax(1)).float()); st['t'] += 1
    return a
if getattr(O, 'POOL', 0): ask0, takes_t = O.Pool.ask, True; O.Pool.ask = ask
else: O.Memory.ask = ask
I.Base.floor = .2; T = R * BT + STAY * len(order); ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), T, O.WIRE, sleep=bool(O.SLEEP)); nm = torch.stack(st['named']).mean(1)
at = lambda r: R * BT + STAY * order.index(r); m = lambda x, rs, a, b: sum(x[at(r) + a:at(r) + b].mean().item() for r in rs) / max(1, len(rs)); lag = lambda r: R - r + order.index(r) * STAY / BT; near, mid, far = [[r for r in range(R) if a <= R - r <= b] for a, b in ((1, 3), (4, max(4, R // 2)), (R // 2 + 1, R))]; old, nev = list(range(R)), list(range(R, R + NEVER)); q = lambda a, b, c, d: sum(ok[r * BT + c:r * BT + d].mean().item() for r in range(a, b)) / (b - a)
tag = ' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('ORG', 'KIND1', 'G', 'GN', 'KN', 'EM', 'REST', 'REOPEN', 'CALL', 'CALLIN', 'SLEEP', 'C', 'M', 'SHELF', 'ALPHA', 'BETA', 'TURN', 'NOV', 'PRICE', 'A0', 'SPAN', 'NEAR', 'UN', 'FADE', 'WAKE', 'TR', 'M', 'KAP', 'DAWN', 'NIGHT', 'NOISE', 'SPLIT', 'POOL', 'GM', 'FLOOR', 'PGJ', 'C', 'BG', 'REV'))
bt = getattr(mem, 'born', 0.); print(f'{tag} born/sheet/room {bt / R:.0f} wire {wire} R {R} N {O.n} | NEW first 24: {q(0, 1, 0, 24):.2f} {q(1, 1 + R // 2, 0, 24):.2f} {q(1 + R // 2, R, 0, 24):.2f} end {q(R // 2, R, 192, 256):.2f} | BACK 1-8 does {m(ok, old, 0, 8):.3f} (never {m(ok, nev, 0, 8):.2f}) names {m(nm, old, 0, 8):.3f} (never {m(nm, nev, 0, 8):.2f}) | names by age 1-3 {m(nm, near, 0, 8):.2f}, 4-{max(4, R // 2)} {m(nm, mid, 0, 8):.2f}, older {m(nm, far, 0, 8):.2f} | 9-16 does {m(ok, old, 8, 16):.2f} ({m(ok, nev, 8, 16):.2f}) | {time.time() - t0:.0f} s', flush=True)
