"""seat maker, 12-30, second part of price.py: WHICH part of what was lived helps or harms in a never-seen room of the same kind, and does it hang on the belly?
Same day as price.py (links never change).  At the reading every copy enters the same new rooms in several ways: as it is; with nothing in memory; and with one part of the memory emptied at the door:
core = what it is thinking (176 numbers) | sheets = the two sheets | bank = the sixteen sheets | hand = what its acts have been leading to | facts = sheets, bank and hand (all but the core)
BELLY=own: its own belly, the same for all ways | BELLY=.5: as in the exam of twenty3.py
python price2.py LIVES ROOMS DICE BRAIN..        env VIS=200 AT=50,100,200 KINDS=c7k"""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
DEV, A = I.DEV, I.A
if DEV != 'cpu': torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; n, R, DICE, F = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3:]; VIS = int(os.environ.get('VIS', 200)); AT = [int(x) for x in os.environ.get('AT', '50,100,200').split(',')]; KN = os.environ.get('KINDS', 'c7k'); assert not set(KN) & set('zlCES' + CHILD)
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
WAYS = {'as lived': (), 'nothing in memory': (0, 1, 2, 3, 4, 5, 6), 'core emptied': (0,), 'sheets emptied': (1,), 'bank emptied': (4, 5), 'hand emptied': (6,), 'facts emptied, core kept': (1, 4, 5, 6)}
@torch.no_grad()
def exam(st, felt, store, seed, belly):
    m = nt * R; W_ = len(WAYS); rp = lambda x: x.view(M, nt, *x.shape[2:]).repeat_interleave(R, 1); S0, F0, B0 = [rp(x) for x in st], felt.view(M, nt, 17).repeat_interleave(R, 1), store.view(M, nt).repeat_interleave(R, 1); zero = J.fresh(M, m, opts=OP); assert len(zero) == 7 and len(S0) == 7
    parts = [(open_(k, M * n * R, torch.Generator(device=DEV).manual_seed(seed * 100 + j), n * R), (torch.arange(M)[:, None] * W_ * m + w * m + j * n * R + torch.arange(n * R)).flatten().to(DEV)) for w in range(W_) for j, (k, _) in enumerate(G)]
    s_ = tuple(torch.cat([z if i in cut else x for cut in WAYS.values()], 1) for i, (x, z) in enumerate(zip(S0, zero))); f_ = torch.cat([torch.zeros_like(F0) if len(cut) == 7 else F0 for cut in WAYS.values()], 1).reshape(-1, 17); b_ = (B0.repeat(1, W_) if belly == 'own' else torch.full((M, W_ * m), float(belly), device=DEV)).reshape(-1); rm = Rooms(parts, b_); out = []
    for t in range(64): s_, f_, ok, _ = look(rm, s_, f_, W_ * m, False); out.append(ok.float().view(M, W_, len(G), n, R).mean(4))
    return torch.stack(out)      # looks, brains, ways, groups, lives
print(time.strftime('%F %H:%M:%S'), 'lives a group', n, 'rooms a life', R, 'visits', VIS, 'kinds', KN, 'dice', DICE, 'device', DEV, flush=True); [print('  brain', i, x) for i, x in enumerate(F)]
st, felt, store = J.fresh(M, nt, opts=OP), torch.zeros(N, 17, device=DEV), torch.full((N,), .5, device=DEV); q = ['old'] * (VIS - VIS // 2) + ['new'] * (VIS // 2); q = [q[i] for i in torch.randperm(VIS, generator=torch.Generator().manual_seed(DICE)).tolist()]; oldk = [CHILD[i % 16] for i in torch.randperm(max(VIS, 16), generator=torch.Generator().manual_seed(DICE + 1)).tolist()]; T = {}; live = torch.zeros(2, 2, M, len(G), device=DEV)
for v in range(VIS + 1):
    if v in AT:
        for belly in ('own', '.5'):
            r = T[v, belly] = exam(st, felt, store, DICE * 1000 + v, belly).cpu(); a, e = r[24:].mean(0), r[:24].mean(0); print(f'-- after {v} visits, belly {belly} (its own is {float(store.mean()):.2f}), {time.time() - t0:.0f} s', flush=True)
            for m in range(M):
                for j, (k, w) in enumerate(G): z = a[m, 1, j]; print(f'   brain {m} {k} {w:4s} | nothing {z.mean():.3f} | ' + ' | '.join(f'{nm} {(a[m, i, j] - z).mean():+.3f} (+-{(a[m, i, j] - z).std() / n ** .5:.3f}, early {(e[m, i, j] - e[m, 1, j]).mean():+.2f})' for i, nm in enumerate(WAYS) if i != 1), flush=True)
        torch.save(dict(G=G, F=F, WAYS=list(WAYS), T=T), f'../maker/evening/price2_{DICE}.pt')
    if v == VIS: break
    new = q[v] == 'new'; by = {}; [by.setdefault(k if new or w == 'all' else oldk[v], []).append(j) for j, (k, w) in enumerate(G)]; rm = Rooms([(open_(k, M * len(js) * n, g, len(js) * n), row(js)) for k, js in by.items()], store); ok_ = torch.zeros(N, device=DEV); pr_ = torch.zeros(N, device=DEV)
    for t in range(64): st, felt, ok, pr = look(rm, st, felt, nt, True); ok_ += ok.float() * pr.float(); pr_ += pr.float()
    store = torch.cat([w.store for w, _ in rm.ws])[rm.back]; live[0, int(new)] += ok_.view(M, len(G), n).sum(2); live[1, int(new)] += pr_.view(M, len(G), n).sum(2)
s = live[0] / live[1].clamp(min=1); print('right while living (it wavers here, as in life): visits to the new kind / the other visits', *(f'| brain {m} ' + ' '.join(f'{k} {w} {s[1, m, j]:.2f}/{s[0, m, j]:.2f}' for j, (k, w) in enumerate(G)) for m in range(M)))
print(time.strftime('%H:%M:%S'), f'{time.time() - t0:.0f} s', 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV != 'cpu' else 0)
