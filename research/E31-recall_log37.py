"""What the shelf holds at the first beat of coming back (12-24 21:30), for comparing ways of recalling in seconds.   python recall_log37.py WIRE R OUT    env ORG=organ37 and its own"""
import os, sys, time; wire, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; BT, STAY, NEVER = 256, 16, 4; sys.argv = ['x', wire, 'life']; t0 = time.time()
import torch; O = __import__(os.environ.get('ORG', 'organ37')); import laws as Lw, infant2 as I, day; from infant2 import DEV
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
order = torch.randperm(R + NEVER, generator=torch.Generator().manual_seed(3)).tolist(); st = dict(t=0, w=None); back = []; Mem = O.Pool if getattr(O, 'POOL', 0) else O.Memory; keys = list(O.SZ)
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in order for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
ask0 = Mem.ask
def ask(s, u, t=None):
    if u.shape[1] == 3:
        now = st['t']; st['t'] += 1; q, rest = divmod(now - R * BT, STAY)
        if now >= R * BT and rest == 0 and q < len(order):
            L0 = s.L.clone(); a = ask0(s, u, t); sm, bc = s.sim.max(2); g = lambda v: v.gather(2, bc); w = st['w'].w; b = s.b; want = torch.zeros(s.B, len(keys)); want[:, keys.index('look')], want[:, keys.index('place')], want[:, keys.index('lamp')], want[:, keys.index('sound')] = (w.att[:, 0] == Lw.LOOK).float(), (w.att[:, 0] == Lw.PLACE).float(), (w.when == Lw.BOTH).float(), 1.
            back.append(dict(room=order[q], each=s.each.clone(), sm=sm, X=g(s.X), N=g(s.N), cnt=g(s.cnt), since=t - g(s.last), L=s.L.clone(), L0=L0, pri=s.pri.clone(), pk=s.pk.clone(), use=s.use.clone(), age=s.age.clone(), span=s.span.clone(), fit=((want[:, None] - s.pk).clamp(min=0).sum(2) == 0), good=(w.v > 0).float().argmax(1), full=(s.cnt > 0).float().mean(2)))
            return a
    return ask0(s, u, t)
Mem.ask = ask; I.Base.floor = .2; ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), R * BT + STAY * len(order), O.WIRE, sleep=True)
torch.save(dict(back=back, order=order, R=R), out); print(f'{out}: {len(back)} rooms, {time.time() - t0:.0f} s, {os.path.getsize(out) / 1e6:.0f} MB', flush=True)
