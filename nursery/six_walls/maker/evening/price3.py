"""seat maker, 12-30, the last reading of the price (what has the evening self to teach?), with three holes of price.py closed.  The links never change.
1. Every copy lives its own order of rooms (ORD orders), so the error is taken over different days, not over copies of one day.
2. 'old' = a day of childhood rooms only: is what helps or harms knowledge of the KIND, or only having lived?
3. COUNCIL: a learner that cannot see what is left over in the teacher's memory learns the average teacher, which can be better than any one of them.  So eight evening selves of eight different days sit in one room and act by the mean of their chances.  This is the most that teaching could give.
LIVED = the evening self as it is; BLANK = the same with nothing in memory, the same belly, the very same rooms (this is how the exam of twenty3.py reads a brain).
Right = the best act was taken, looks 25-64, the most likely act, as in the exam; 'early' = looks 1-24.
python price3.py LIVES ROOMS DICE BRAIN..   (brain: file in out/snap, or path@copy)       env VIS=800 AT=400,600,800 KINDS=c7k ORD=24 BELLY=own,.5"""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
DEV, A = I.DEV, I.A
if DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; n, R, DICE, F = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; ev = os.environ.get; VIS, ORD = int(ev('VIS', 800)), int(ev('ORD', 24)); AT = [int(x) for x in ev('AT', '400,600,800').split(',')]; KN = ev('KINDS', 'c7k'); BEL = ev('BELLY', 'own,.5').split(','); assert not set(KN) & set('zlCES' + CHILD) and n % 8 == 0 and n % ORD == 0 and ORD >= 8
G = [(k, w) for w in ('half', 'old') for k in KN]; M, nt = len(F), len(G) * n; N = M * nt; g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); t0 = time.time()
def one(x):
    if '@' in x: f, m = x.split('@'); return {k: v[None].to(DEV).float() for k, v in torch.load(f, map_location='cpu', weights_only=False)[int(m)].items()}
    return J.load([f'out/snap/{x}.pt'])
q = [one(x) for x in F]; p = {k: torch.cat([x[k] for x in q]) for k in q[0]}
num = lambda x, m: x.float() if torch.is_tensor(x) else torch.zeros(m, device=DEV)
class Rooms:
    """several rooms side by side; rows: which lives sit in which"""
    def __init__(s, parts, store): s.ws = parts; s.order = torch.cat([r for _, r in parts]); s.back = s.order.argsort(); s.cut = [len(r) for _, r in parts]; [setattr(w, 'store', store[r].clone()) for w, r in parts]
    def sense(s): [w.sense() for w, _ in s.ws]; return [torch.cat([num(getattr(w, k), w.n) if k != 'sound' or torch.is_tensor(w.sound) else torch.zeros(w.n, 8, device=DEV) for w, _ in s.ws])[s.back] for k in ('look', 'store', 'lamp', 'sound', 'alive')]
    def step(s, a): o = [w.step(x) for (w, _), x in zip(s.ws, a[s.order].split(s.cut))]; r, e, ok, pr = (torch.cat([x[j] for x in o])[s.back] for j in range(4)); return e, ok, pr, torch.cat([w.savour if hasattr(w, 'savour') else x[0] for (w, _), x in zip(s.ws, o)])[s.back]
def open_(k, m, gen): w = I.WORLDS[k](m, gen, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = m; return w
@torch.no_grad()
def look(rm, st, felt, m, act, c=1):      # one look of m rooms a brain, c minds in every room (they act by the mean of their chances)
    s5 = rm.sense(); lk, al = s5[0], s5[4]; V = lambda x: x.view(M, m, *x.shape[1:]).float().repeat_interleave(c, 1); lg, _, _, st = J.beat(p, *[V(x) for x in (s5[0], s5[1], s5[2], s5[3])], felt.view(M, m * c, 17), st, OP); pr_ = lg.reshape(M * m, c, A).softmax(2).mean(1)
    a = torch.multinomial(pr_, 1, generator=g)[:, 0] if act else pr_.argmax(1); e, ok, pr, sv = rm.step(a); return st, J.felt_of(lk, e, a, sv, al).repeat_interleave(c, 0), ok & (al > 0), pr
@torch.no_grad()
def exam(st, felt, store, seed, belly):
    m = nt * R; rp = lambda x: x.view(M, nt, *x.shape[2:]).repeat_interleave(R, 1); B0 = rp(store.view(M, nt)).reshape(-1) if belly == 'own' else torch.full((M * m,), float(belly), device=DEV); F1 = felt.view(M, nt, 17); out = []
    rooms = lambda: Rooms([(open_(k, M * n * R, torch.Generator(device=DEV).manual_seed(seed * 100 + j)), (torch.arange(M)[:, None] * m + j * n * R + torch.arange(n * R)).flatten().to(DEV)) for j, (k, _) in enumerate(G)], B0)      # the same dice every time: the very same rooms
    mates = (torch.arange(nt, device=DEV) // 8 * 8)[:, None] + torch.arange(8, device=DEV); mates = mates.repeat_interleave(R, 0).flatten()      # row (life, room) -> the eight lives of its council: eight different orders of the day
    for arm in ('LIVED', 'BLANK', 'COUNCIL'):
        rm = rooms(); c = 8 if arm == 'COUNCIL' else 1; s_ = tuple(rp(x) for x in st) if arm == 'LIVED' else J.fresh(M, m, opts=OP) if arm == 'BLANK' else tuple(x[:, mates] for x in st); f_ = (rp(F1) if arm == 'LIVED' else torch.zeros(M, m, 17, device=DEV) if arm == 'BLANK' else F1[:, mates]).reshape(-1, 17); o = []
        for t in range(64): s_, f_, ok, _ = look(rm, s_, f_, m, False, c); o.append(ok.float().view(M, len(G), n, R).mean(3))
        out.append(torch.stack(o)); del s_, f_
    return torch.stack(out, 2)      # looks, brains, arms, groups, lives
QQ = []; PL = []
for o in range(ORD): q_ = [(0, j) for j in range(VIS - VIS // 2)] + [(1, j) for j in range(VIS // 2)]; PL.append([q_[i] for i in torch.randperm(VIS, generator=torch.Generator().manual_seed(DICE * 1000 + o)).tolist()])
def kinds(v):      # which kind every row lives in at visit v
    K_ = []
    for k, w in G:
        for i in range(n): o = i % ORD; new, j = PL[o][v]; K_.append(CHILD[(j + o) % 16] if not new else k if w == 'half' else CHILD[(j + o + 8) % 16])
    return K_ * M
print(time.strftime('%F %H:%M:%S'), 'lives a group', n, 'rooms a life', R, 'visits', VIS, 'orders', ORD, 'kinds', KN, 'dice', DICE, 'device', DEV, 'numbers a mind', sum(x[0, 0].numel() for x in J.fresh(1, 1, opts=OP)), flush=True); [print('  brain', i, x) for i, x in enumerate(F)]
st, felt, store, T = J.fresh(M, nt, opts=OP), torch.zeros(N, 17, device=DEV), torch.full((N,), .5, device=DEV), {}; live = torch.zeros(2, 2, N, device=DEV); se = lambda x: x.view(-1, ORD).mean(0).std() / ORD ** .5      # over the orders of the day
for v in range(VIS + 1):
    if v in AT:
        for b in BEL:
            r = T[v, b] = exam(st, felt, store, DICE * 1000 + v, b).cpu(); a, e = r[24:].mean(0), r[:24].mean(0); print(f'-- after {v} visits ({v * 64} looks), belly {b} (its own is {float(store.mean()):.2f}), {time.time() - t0:.0f} s', flush=True)
            for m in range(M):
                for j, (k, w) in enumerate(G): z, y = a[m, 1, j], e[m, 1, j]; print(f'   brain {m} {k} {w:4s} | BLANK {z.mean():.3f} | LIVED {(a[m, 0, j] - z).mean():+.3f} (+-{se(a[m, 0, j] - z):.3f}) | COUNCIL {(a[m, 2, j] - z).mean():+.3f} (+-{se(a[m, 2, j] - z):.3f}) | early: BLANK {y.mean():.3f} LIVED {(e[m, 0, j] - y).mean():+.3f} COUNCIL {(e[m, 2, j] - y).mean():+.3f}', flush=True)
        torch.save(dict(G=G, F=F, ORD=ORD, T=T), f'../maker/evening/price3_{DICE}.pt')
    if v == VIS: break
    K_ = kinds(v); by = {}; [by.setdefault(k, []).append(i) for i, k in enumerate(K_)]; new = torch.tensor([k in KN for k in K_], device=DEV).long(); rm = Rooms([(open_(k, len(r), g), torch.tensor(r, device=DEV)) for k, r in by.items()], store); ok_ = torch.zeros(N, device=DEV); pr_ = torch.zeros(N, device=DEV)
    for t in range(64): st, felt, ok, pr = look(rm, st, felt, nt, True); ok_ += ok.float() * pr.float(); pr_ += pr.float()
    store = torch.cat([w.store for w, _ in rm.ws])[rm.back]; live[0].scatter_add_(0, new[None], ok_[None]); live[1].scatter_add_(0, new[None], pr_[None])
s = live.view(2, 2, M, len(G), n).sum(4); s = s[0] / s[1].clamp(min=1); print('right while living (it wavers here, as in life): new kind / childhood', *(f'| brain {m} ' + ' '.join(f'{k} {w} {s[1, m, j]:.2f}/{s[0, m, j]:.2f}' for j, (k, w) in enumerate(G)) for m in range(M)))
print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f} s', 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV != 'cpu' else 0, flush=True)
