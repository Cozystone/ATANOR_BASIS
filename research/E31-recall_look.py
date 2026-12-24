"""Who speaks on coming back? (12-24 20:26; a look inside the untrained memory, nothing is changed)   python recall_look.py WIRE R    env as organ31/longlife"""
import os, sys; wire, R = sys.argv[1], int(sys.argv[2]); BT, STAY = 256, 24; sys.argv = ['x', wire, 'life']
import torch; O = __import__(os.environ.get('ORG', 'organ31')); import laws as Lw, infant2 as I, day; from infant2 import DEV
back = [b for b in (1, 2, 4, 8, 16) if b < R - 1] + [R - 1]; order = torch.randperm(len(back) + 2, generator=torch.Generator().manual_seed(3)).tolist(); rows, st = [], dict(t=0)
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + 1, BT; super().__init__(n, g, hid); st['w'] = s; tail = [R - 1 - b for b in back] + [R, R + 1]; s.tail = [tail[k] for k in order]; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in s.tail for _ in range(STAY)] + [s.rooms[R + 1]]; s.w = s.plan[0]
ask0 = O.Memory.ask
def ask(s, u, t=None):
    a = ask0(s, u, t) if t is not None else ask0(s, u)
    if u.shape[1] == 3:
        t = st['t']; st['t'] += 1; q, rest = divmod(t - R * BT, STAY)
        if t >= R * BT and q < len(order) and rest < 8:
            w = st['w'].rooms[st['w'].tail[q]]; want = torch.zeros(s.B, 6); want[:, 0], want[:, 1], want[:, 2], want[:, 4] = (w.att[:, 0] == Lw.LOOK).float(), (w.att[:, 0] == Lw.PLACE).float(), (w.when == Lw.BOTH).float(), 1.
            fit = ((want[:, None] - s.pk).clamp(min=0).sum(2) == 0); extra = (s.pk - want[:, None]).clamp(min=0).sum(2); know = (s.sim.amax(2) >= O.TH).float().mean(2); good = w.v > 0; says = s.each[..., 0]; right = (says.argmax(2) == good.float().argmax(1)[:, None]) & (says.amax(2) > 0)      # does this sheet, asked alone, name the good thing?
            L = s.w.mean(2) if hasattr(s, 'w') else s.L; f = lambda m_: ((L * m_).sum(1), know.mul(m_).sum(1) / m_.sum(1).clamp(min=1), (right * m_).sum(1) / m_.sum(1).clamp(min=1), m_.sum(1)); val = a[..., 0]; ok = (val.argmax(1) == good.float().argmax(1)).float()
            rows.append((order[q], rest, ok, *f((fit & (extra == 0)).float()), *f((fit & (extra == 1)).float()), *f((fit & (extra >= 2)).float()), *f((~fit).float()), (L * right).sum(1), right.any(1).float(), right[s.b, L.argmax(1)].float()))
    return a
O.Memory.ask = ask; I.Base.floor = .2; ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), R * BT + STAY * len(order), O.WIRE, sleep=True)
print(f'{os.environ.get("ORG", "organ31")} wire {wire} G {os.environ.get("G")} GN {os.environ.get("GN")} KN {os.environ.get("KN")} REOPEN {os.environ.get("REOPEN")} EM {os.environ.get("EM")} | beats 1-8 back in a room. For each family of sheets: share of the voice / share of the things in view it knows / how often it alone would name the good thing / how many there are')
for k, name in enumerate([f'{b} ago' for b in back] + ['never', 'never']):
    x = [torch.stack([torch.as_tensor(v).float().mean() for v in r[2:]]) for r in rows if r[0] == k]; x = torch.stack(x).mean(0).tolist(); g = lambda i: '/'.join(f'{v:.2f}' for v in x[i:i + 3]) + f'/{x[i + 3]:.1f}'; print(f'  {name:7s} asked alone it would do {x[0]:.2f} | exact {g(1)} | one sense too many {g(5)} | two or more too many {g(9)} | lacks a sense {g(13)} | voice on sheets that are right now {x[17]:.2f}, any right one {x[18]:.2f}, the loudest is right {x[19]:.2f}', flush=True)
