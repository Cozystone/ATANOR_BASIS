"""seat maker, 12-30: what has the evening self to teach?  (asked for by the lead before anything is built)
The links never change here.  Many copies live one uncut day of 51,200 looks as in night/live/twenty3.py: visits of 64 looks, half of them rooms of childhood, half one kind never lived; quick memory, belly and last feeling go on from visit to visit.
At some moments of the day every copy is led into rooms of that kind it has never seen, once as it is (LIVED) and once with its quick memory emptied (BLANK), belly the same, the rooms the same to the last die.  LIVED - BLANK is all the evening self could teach.
'all': the same for a day spent in that kind alone, the most a day can give.
ROOM: in the same rooms the stay goes on for 64 more looks: who has been there since the first look, against one whose memory is emptied at look 64.  What knowing THIS room gives (not the kind).
Right = the best act was taken, at the looks the exam asks (from the 25th of a stay); 'early' = looks 1-24.
python price.py LIVES ROOMS DICE BRAIN..        env VIS=800 AT=0,25,100,400,800 KINDS=c7k"""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
DEV, A = I.DEV, I.A
if DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; n, R, DICE, F = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; VIS = int(os.environ.get('VIS', 800)); AT = [int(x) for x in os.environ.get('AT', '0,25,100,400,800').split(',')]; KN = os.environ.get('KINDS', 'c7k'); assert not set(KN) & set('zlCES' + CHILD)
G = [(k, w) for w in ('half', 'all') for k in KN]; M, nt = len(F), len(G) * n; N = M * nt; p = J.load([f'out/snap/{x}.pt' for x in F]); g = torch.Generator(device=DEV).manual_seed(DICE); torch.manual_seed(DICE); t0 = time.time()
row = lambda q: (torch.arange(M)[:, None, None] * nt + torch.tensor(q)[None, :, None] * n + torch.arange(n)[None, None]).flatten().to(DEV)      # the rows of the groups q, for every brain
num = lambda x, m: x.float() if torch.is_tensor(x) else torch.zeros(m, device=DEV)
class Rooms:
    """several rooms side by side; rows: which lives sit in which"""
    def __init__(s, parts, store): s.ws = parts; s.order = torch.cat([r for _, r in parts]); s.back = s.order.argsort(); s.cut = [len(r) for _, r in parts]; [setattr(w, 'store', store[r].clone()) for w, r in parts]
    def sense(s): [w.sense() for w, _ in s.ws]; return [torch.cat([num(getattr(w, k), w.n) if k != 'sound' or torch.is_tensor(w.sound) else torch.zeros(w.n, 8, device=DEV) for w, _ in s.ws])[s.back] for k in ('look', 'store', 'lamp', 'sound', 'alive')]
    def step(s, a): o = [w.step(x) for (w, _), x in zip(s.ws, a[s.order].split(s.cut))]; r, e, ok, pr = (torch.cat([x[j] for x in o])[s.back] for j in range(4)); return e, ok, pr, torch.cat([w.savour if hasattr(w, 'savour') else x[0] for (w, _), x in zip(s.ws, o)])[s.back]
def open_(k, m, gen, wide): w = I.WORLDS[k](m, gen, False); w.floor = .2; w.harm = 1.; w.room = k; w.wide = wide; return w
@torch.no_grad()
def look(rm, st, felt, m, act):      # one look of m lives a brain
    lk, store, lamp, snd, al = rm.sense(); V = lambda x: x.view(M, m, *x.shape[1:]).float(); lg, _, _, st = J.beat(p, V(lk), V(store), V(lamp), V(snd), V(felt), st, OP); lp = lg.reshape(M * m, A)
    a = torch.multinomial(lp.softmax(1), 1, generator=g)[:, 0] if act else lp.argmax(1); e, ok, pr, sv = rm.step(a); return st, J.felt_of(lk, e, a, sv, al), ok & (al > 0), pr
@torch.no_grad()
def exam(st, felt, store, seed):
    """every copy in R rooms never seen: LIVED, BLANK, and one that is emptied at look 64.  -> arms x looks/4 x brains x groups x lives, share right"""
    m = nt * R; rp = lambda x: x.view(M, nt, *x.shape[2:]).repeat_interleave(R, 1); S0, F0, B0 = [rp(x) for x in st], felt.view(M, nt, 17).repeat_interleave(R, 1).reshape(M * m, 17), store.view(M, nt).repeat_interleave(R, 1).reshape(-1); parts, zero = [], [J.fresh(M, m, opts=OP) for _ in range(2)]
    for arm in range(3):
        for j, (k, _) in enumerate(G):      # the same dice for the three arms: the very same rooms; the same rooms for every brain are not needed
            rows = (torch.arange(M)[:, None] * 3 * m + arm * m + j * n * R + torch.arange(n * R)).flatten().to(DEV); parts.append((open_(k, len(rows), torch.Generator(device=DEV).manual_seed(seed * 100 + j), n * R), rows))
    three = lambda a, b, c: torch.cat([a.view(M, m, *a.shape[1:]) if a.shape[0] == M * m else a, b, c], 1); st3 = tuple(torch.cat([a, b, c], 1) for a, b, c in zip(S0, *zero)); f3 = torch.cat([F0.view(M, m, 17), torch.zeros(M, 2 * m, 17, device=DEV)], 1).reshape(-1, 17); b3 = B0.view(M, m).repeat(1, 3).reshape(-1)
    rm = Rooms(parts, b3); out = []
    for t in range(128):
        if t == 64: z = J.fresh(M, m, opts=OP); st3 = tuple(torch.cat([x[:, :2 * m], y], 1) for x, y in zip(st3, z)); f3 = f3.view(M, 3 * m, 17).clone(); f3[:, 2 * m:] = 0.; f3 = f3.reshape(-1, 17)
        st3, f3, ok, _ = look(rm, st3, f3, 3 * m, False); out.append(ok.float().view(M, 3, len(G), n, R).mean(4))
    return torch.stack(out)      # looks, brains, arms, groups, lives
print(time.strftime('%F %H:%M:%S'), 'lives a group', n, 'rooms a life', R, 'visits', VIS, 'kinds', KN, 'dice', DICE, 'device', DEV, flush=True); [print('  brain', i, x) for i, x in enumerate(F)]
st, felt, store = J.fresh(M, nt, opts=OP), torch.zeros(N, 17, device=DEV), torch.full((N,), .5, device=DEV); q = ['old'] * (VIS - VIS // 2) + ['new'] * (VIS // 2); q = [q[i] for i in torch.randperm(VIS, generator=torch.Generator().manual_seed(DICE)).tolist()]; oldk = [CHILD[i % 16] for i in torch.randperm(max(VIS, 16), generator=torch.Generator().manual_seed(DICE + 1)).tolist()]; T = {}; live = torch.zeros(2, 2, M, len(G), device=DEV)
for v in range(VIS + 1):
    if v in AT:
        r = T[v] = exam(st, felt, store, DICE * 1000 + v).cpu(); a, e = r[24:64].mean(0), r[:24].mean(0); b, h = r[88:].mean(0), r[64:88].mean(0); print(f'-- after {v} visits ({v * 64} looks), {time.time() - t0:.0f} s', flush=True)
        for m in range(M):
            for j, (k, w) in enumerate(G): d = a[m, 0, j] - a[m, 1, j]; s = b[m, 1, j] - b[m, 2, j]; print(f'   brain {m} {k} {w:4s} | LIVED {a[m, 0, j].mean():.3f} BLANK {a[m, 1, j].mean():.3f}  = {d.mean():+.3f} (+-{d.std() / n ** .5:.3f}), early {(e[m, 0, j] - e[m, 1, j]).mean():+.3f} | ROOM known {b[m, 1, j].mean():.3f} just come {b[m, 2, j].mean():.3f} = {s.mean():+.3f}, early {(h[m, 1, j] - h[m, 2, j]).mean():+.3f}', flush=True)
        torch.save(dict(G=G, F=F, T=T), f'../maker/evening/price_{DICE}.pt')
    if v == VIS: break
    new = q[v] == 'new'; by = {}; [by.setdefault(k if new or w == 'all' else oldk[v], []).append(j) for j, (k, w) in enumerate(G)]; rm = Rooms([(open_(k, M * len(js) * n, g, len(js) * n), row(js)) for k, js in by.items()], store); ok_ = torch.zeros(N, device=DEV); pr_ = torch.zeros(N, device=DEV)
    for t in range(64): st, felt, ok, pr = look(rm, st, felt, nt, True); ok_ += ok.float() * pr.float(); pr_ += pr.float()
    store = torch.cat([w.store for w, _ in rm.ws])[rm.back]; live[0, int(new)] += ok_.view(M, len(G), n).sum(2); live[1, int(new)] += pr_.view(M, len(G), n).sum(2)
s = live[0] / live[1].clamp(min=1); print('right while living (it wavers here, as in life): visits to the new kind / the other visits', *(f'| brain {m} ' + ' '.join(f'{k} {w} {s[1, m, j]:.2f}/{s[0, m, j]:.2f}' for j, (k, w) in enumerate(G)) for m in range(M)))
print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f} s', 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV != 'cpu' else 0)
