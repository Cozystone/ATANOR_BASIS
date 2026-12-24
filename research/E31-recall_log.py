"""Everything a shelf knows at the moment it comes back to a room (12-24 20:40), written down once so that ways of recalling can be compared in seconds.   python recall_log.py WIRE R OUT      env N KIND1 and organ28's own
The life is organ28's own (nothing helps it to recall). Per cell four sums are kept beside it: evidence against the whole shelf when it knew / always, squared error when it knew, times it knew."""
import os, sys, time; wire, R, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; BT, STAY, NEVER = 256, 16, 4; sys.argv = ['x', wire, 'life']; t0 = time.time()
import torch, organ28 as O, laws as Lw, infant2 as I, day; from infant2 import DEV
if os.environ.get('KIND1'): day.KIND = [day.NEWK[int(os.environ['KIND1'])]] * 4
order = torch.randperm(R + NEVER, generator=torch.Generator().manual_seed(3)).tolist(); st = dict(t=0, w=None, ids=0); M = O.Memory; EX = ('id', 'Ek', 'Ea', 'X', 'Nk', 'Na', 'born_t'); M.PARTS = M.PARTS + EX; ev, back = [], []
class Long(day.Day):
    def __init__(s, n, g, hid): day.R, day.BT = R + NEVER, BT; super().__init__(n, g, hid); st['w'] = s; s.plan = [s.rooms[r] for r in range(R) for _ in range(BT)] + [s.rooms[x] for x in order for _ in range(STAY)] + [s.rooms[0]]; s.w = s.plan[0]
init0, ask0, write0, night0 = M.__init__, M.ask, M.write, O.night
def init(s, pk, span):
    init0(s, pk, span); B, m = pk.shape[:2]; s.id = torch.arange(st['ids'], st['ids'] + m).float().expand(B, -1).clone(); st['ids'] += m
    for k in EX[1:]: setattr(s, k, torch.zeros(B, m, O.C))
def room(t): return t // BT if t < R * BT else 100 + (t - R * BT) // STAY
def ask(s, u):
    a = ask0(s, u)
    if u.shape[1] == 3:
        t = st['t']; st['t'] += 1; st['now'] = t; rest = (t - R * BT) % STAY
        if t >= R * BT and rest < 8 and (t - R * BT) // STAY < len(order):
            sm, bc = s.sim.max(2); g = lambda x: x.gather(2, bc); w = st['w'].w; back.append(dict(room=order[(t - R * BT) // STAY], beat=rest, each=s.each[..., 0].clone(), know=sm >= O.TH, simm=sm, L=s.L.clone(), pri=s.pri.clone(), pk=s.pk.clone(), id=s.id.clone(), good=(w.v > 0).float().argmax(1), kind_when=w.when.clone(), kind_att=w.att[:, 0].clone(), **{k: g(getattr(s, k)) for k in EX[1:] + ('cnt', 'last')}))
    return a
def write(s, j, on, y, t):
    b = s.b; sim = s.sim[b, :, :, j]; best, bc = sim.max(2); known = best >= O.TH; L = s.L; c0 = s.cnt.clone(); x = write0(s, j, on, y, t); o = on[:, None]; rel = (-O.BETA * x - (L * (-O.BETA * x).exp()).sum(1, keepdim=True).clamp(min=1e-30).log()) * o; new = ~known & (o > 0)
    c = torch.where(known, bc, (s.last == (t if not torch.is_tensor(t) else t[:, None, None])).float().argmax(2))[..., None]      # a cell just born: the one stamped with this moment
    for k in EX[1:]: v = getattr(s, k); v.scatter_(2, c, torch.where(new[..., None], 0., v.gather(2, c)))
    s.born_t.scatter_(2, c, torch.where(new[..., None], (torch.full_like(o, float(t)) if not torch.is_tensor(t) else t[:, None])[..., None], s.born_t.gather(2, c)))
    kn = (known * o)[..., None]; s.Ek.scatter_add_(2, c, rel[..., None] * kn); s.Ea.scatter_add_(2, c, rel[..., None]); s.X.scatter_add_(2, c, x[..., None] * kn); s.Nk.scatter_add_(2, c, kn); s.Na.scatter_add_(2, c, o.expand(-1, s.m)[..., None].contiguous())
    if s.m == O.M and not torch.is_tensor(t): ev.append((room(st['now']), x.half(), known, on.bool(), s.id.clone(), L.half()))
    return x
def night(mem, sc, g): return night0(mem, sc, g)
M.__init__, M.ask, M.write, O.night = init, ask, write, night; I.Base.floor = .2
ok, mem, note = O.walk(Long(O.n, torch.Generator(DEV).manual_seed(7), False), R * BT + STAY * len(order), O.WIRE, sleep=True)
torch.save(dict(back=back, ev=dict(room=torch.tensor([e[0] for e in ev]), x=torch.stack([e[1] for e in ev]), known=torch.stack([e[2] for e in ev]), on=torch.stack([e[3] for e in ev]), id=torch.stack([e[4] for e in ev]), L=torch.stack([e[5] for e in ev])), order=order, R=R, ok=ok), out); print(f'{out}: {len(back)} moments of coming back, {len(ev)} events, {time.time() - t0:.0f} s, {os.path.getsize(out) / 1e6:.0f} MB', flush=True)
