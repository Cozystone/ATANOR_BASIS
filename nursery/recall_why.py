"""Is it gone, or only out of reach? (12-24 21:12)  A life of R rooms, then every room again, 16 beats each. At the first beat back, by how long ago: does the shelf name the good thing; would it, if only the sheets that hear all that matters spoke;
does any such sheet still know the good thing; how many of its answers for the room are left.   python recall_why.py WIRE R    env ORG, N and the organ's own"""
import os, sys, time; wire, R = sys.argv[1], int(sys.argv[2]); BT, STAY, NEVER = 256, 16, 4; sys.argv = ['x', wire, 'life']; t0 = time.time()
import torch; O = __import__(os.environ.get('ORG', 'organ37')); import laws as Lw, infant2 as I, day; from infant2 import DEV
torch.manual_seed(1000 + int(wire))      # ties are broken by the same tosses every time (24 December, 22:55)
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
order = torch.randperm(R + NEVER, generator=torch.Generator().manual_seed(3)).tolist(); st = dict(t=0, w=None); rows = {}; Mem = O.Pool if getattr(O, 'POOL', 0) else O.Memory; keys = list(O.SZ)
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in order for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
ask0 = Mem.ask
def ask(s, u, t=None):
    a = ask0(s, u, t)
    if u.shape[1] == 3:
        t = st['t']; st['t'] += 1; q, rest = divmod(t - R * BT, STAY)
        if t >= R * BT and rest == 0 and q < len(order):
            w = st['w'].w; good = (w.v > 0).float().argmax(1); b = s.b; want = torch.zeros(s.B, len(keys)); want[:, keys.index('look')], want[:, keys.index('place')], want[:, keys.index('lamp')], want[:, keys.index('sound')] = (w.att[:, 0] == Lw.LOOK).float(), (w.att[:, 0] == Lw.PLACE).float(), (w.when == Lw.BOTH).float(), 1.
            fit = ((want[:, None] - s.pk).clamp(min=0).sum(2) == 0); extra = (s.pk - want[:, None]).clamp(min=0).sum(2); best = s.best if hasattr(s, 'best') else s.sim.amax(2); know = best >= O.TH; says = s.each[..., 0]; nm = lambda wt: ((wt[..., None] * says).sum(1) + 1e-6 * torch.rand(s.B, 3)).argmax(1) == good; kg = know[b, :, good] & (says[b, :, good] > .2); right = kg & (says.argmax(2) == good[:, None])
            f = lambda m_: (m_ & right).any(1).float().mean().item(); has = fit.any(1).float(); ex = fit & (extra == 0); r = order[q]; age = 'never' if r >= R else '1-3' if R - r <= 3 else '4-12' if R - r <= 12 else '13-24' if R - r <= 24 else '25+'
            rows.setdefault(age, []).append([nm(s.L).float().mean().item(), nm(fit.float()).float().mean().item(), nm(know.float().mean(2)).float().mean().item(), f(fit), f(ex), has.mean().item(), ex.any(1).float().mean().item(), ((know.float().mean(2) * ex).sum(1) / ex.sum(1).clamp(min=1)).sum().item() / max(1., ex.any(1).sum().item()), ((know.float().mean(2) * (fit & ~ex)).sum(1) / (fit & ~ex).sum(1).clamp(min=1)).sum().item() / max(1., (fit & ~ex).any(1).sum().item())])
    return a
Mem.ask = ask; I.Base.floor = .2; ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), R * BT + STAY * len(order), O.WIRE, sleep=True)
print(' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('ORG', 'KIND1', 'POOL', 'GM', 'C', 'BG', 'SPLIT', 'PGJ', 'SPAN', 'TURN', 'SLOTS', 'REV')), f'wire {wire} R {R} N {O.n} | {time.time() - t0:.0f} s')
for age in ('1-3', '4-12', '13-24', '25+', 'never'):
    if age in rows: x = torch.tensor(rows[age]).mean(0).tolist(); print(f'  rooms ago {age:6s}: names it {x[0]:.2f} | all who know, alike {x[2]:.2f} | told: only sheets that hear all that matters {x[1]:.2f} | some such sheet still says it {x[3]:.2f}, the exact one {x[4]:.2f} (there is one in {x[6]:.2f} of lives) | things still known: exact {x[7]:.2f}, those that hear more {x[8]:.2f}', flush=True)
