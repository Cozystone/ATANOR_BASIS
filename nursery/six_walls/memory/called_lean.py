"""(12-30 05:30, seat 기억; no card) Why does coming-when-called wear out at home though the turned rule keeps childhood?  For copies that really lived (TAG/d*.pt):
 1. on which links does the act at a call lean (gradient of the log-chance of the called thing, and of an act drawn from her own leaning, at the look of the call, the child's own memory in hand), and which of the ways they went moved it;
 2. how loosely does the turned rule hold those links: g W g, beside the same for the acts of childhood's rooms.
python called_lean.py TAG PART LIVES"""
import os, sys, time, torch; TAG, PART, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); ME = 'WORK/memory_seat/'; LH = 'WORK/life_home'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', LH + '/rooms']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, home_room as H, home_more, home_ways, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, nights; torch.set_num_threads(4); t0 = time.time(); OP = 1901858568
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); NM = torch.load(ME + 'shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM); P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); PZ = J.load([Z['brain']]); OFF = {k: (a, b, z) for k, a, b, z in NM if k in P0}; rest = {k: v for k, v in P0.items() if k not in OFF}
flat = lambda p: torch.cat([p[k].reshape(len(p[k]), -1).float() if k in p else torch.zeros(1, b - a) for k, a, b, z in NM], 1); named = lambda x: {**{k: v.expand(len(x), *v.shape[1:]) for k, v in rest.items()}, **{k: x[:, a:b].reshape(len(x), *z) for k, (a, b, z) in OFF.items()}}
th0, thz = flat(P0), flat(PZ); print('the child now and the brain the copies were born with: apart', float((th0 - thz).abs().max())); B = torch.load(f'{LH}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = list(torch.load(f'{LH}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); D = torch.cat([flat({k: v[None] for k, v in b.items()}) for b in B]) - th0
def lives(room, n, looks, st=None, felt=None, seed=5):      # a room lived by the brain at birth; what was seen at every look, and the memory just before it
    w = I.WORLDS[room](n, torch.Generator().manual_seed(seed), True); w.floor, w.harm, w.room, w.wide = .2, 1., room, 1; return w
@torch.no_grad()
def calls():      # home as called2.py: the child's memory, WARM looks by the die, then a call every ten looks, belly as it is
    w = I.WORLDS['^'](N, torch.Generator().manual_seed(13), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(N, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(N, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(N, 1); st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']); felt = Z['felt'].repeat(N, 1); g = torch.Generator().manual_seed(14); g2 = torch.Generator().manual_seed(77); out = []; p = named(th0)
    for t in range(60 + 80):
        c = t >= 60 and (t - 60) % 10 == 0
        if c: new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (N,), generator=g2)) % 3; w.do('feed', new); w.do('call', new)
        w.sense(); lk = w.look.clone(); z = lambda k, *d: getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(N, *d); x = torch.cat([lk.flatten(1).float(), z('sound', 8), w.store.float()[:, None], z('lamp')[:, None], felt], 1); al = w.alive.clone(); was = st
        lg, _, _, st = J.beat(p, lk[None].float(), w.store[None].float(), z('lamp')[None], z('sound', 8)[None], felt[None], st, OP); lg = lg.reshape(N, 4); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0]
        if c: out.append((x, tuple(s[0].clone() for s in was), (w.o == new[:, None]).float().argmax(1), lg.softmax(1)))
        r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour, al.float())
    return out
@torch.no_grad()
def olds(n=6, looks=40):      # childhood's rooms: every tenth look
    out = []; p = named(th0)
    for i, k in enumerate('yIL892ADGHKNPRJm'):
        g = torch.Generator().manual_seed(31 + i); w = I.WORLDS[k](n, torch.Generator().manual_seed(50 + i), False); w.floor, w.harm, w.room, w.wide = .2, 1., k, 1; st, felt = J.fresh(1, n, opts=OP), torch.zeros(n, 17)
        for t in range(looks):
            w.sense(); lk = w.look.clone(); z = lambda k_, *d: getattr(w, k_).float() if torch.is_tensor(getattr(w, k_)) else torch.zeros(n, *d); x = torch.cat([lk.flatten(1).float(), z('sound', 8), w.store.float()[:, None], z('lamp')[:, None], felt], 1); al = w.alive.clone(); was = st
            lg, _, _, st = J.beat(p, lk[None].float(), w.store[None].float(), z('lamp')[None], z('sound', 8)[None], felt[None], st, OP); lg = lg.reshape(n, 4); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0]
            if t % 10 == 9: out.append((x, tuple(s[0].clone() for s in was), a, lg.softmax(1)))
            r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour if hasattr(w, 'savour') else r, al.float())
    return out
def leans(rec, acts, seed=3):      # -> samples x links: the gradient of the log-chance of one act a sample (the memory taken as it was)
    g = torch.Generator().manual_seed(seed); G = []
    for x, st, to, pr in rec:
        n = len(x); leaf = th0.expand(n, -1).clone().requires_grad_(); a = to if acts == 'the called' else torch.multinomial(pr, 1, generator=g)[:, 0]
        with torch.enable_grad(): lg = J.beat(named(leaf), x[:, None, :24].reshape(n, 1, 3, 8), x[:, None, 32], x[:, None, 33], x[:, None, 24:32], x[:, None, 34:51], tuple(s[:, None] for s in st), OP)[0]; l = lg.reshape(n, 4).log_softmax(1).gather(1, a[:, None]).sum(); G.append(torch.autograd.grad(l, leaf)[0])
    return torch.cat(G)
C, O = calls(), olds(); pr = torch.cat([c[3] for c in C]); to = torch.cat([c[2] for c in C]); print('calls %d, chance of the called thing %.2f, rest %.2f, sure of itself %.2f | %.0f s' % (len(to), float(pr.gather(1, to[:, None]).mean()), float(pr[:, 3].mean()), float(pr.max(1)[0].mean()), time.time() - t0), flush=True)
Gc, Go, Oo = leans(C, 'the called'), leans(C, 'own'), leans(O, 'own'); print('%.0f s for the leanings' % (time.time() - t0), flush=True); torch.save(dict(Gc=Gc, Go=Go, Oo=Oo, D=D, arms=arms, NM=NM, TAG=TAG, PART=PART), ME + 'kt/called_lean.pt')
T = nights.own(ME + 'axes_one5.pt', NM, 1, free=False); W = T.W[0]; free = lambda G: torch.cat([(T.turn(g[None]) ** 2 * T.W).sum(1) for g in G]); q = lambda x: '%.3g' % float(x)
print('how loosely the turned rule holds what an act leans on (g W g, mean; beside plain g g): at a call', q(free(Go).mean()), q(Go.square().sum(1).mean()), '| in the rooms of childhood', q(free(Oo).mean()), q(Oo.square().sum(1).mean()))
print('change told to the first order, mean over calls of the log-chance of the called thing | half the mean square for her own acts at calls | the same in the rooms of childhood')
for a, d in zip(arms, D): print(f'  {a:30s} {q((Gc @ d).mean())} | {q((Go @ d).square().mean() / 2)} | {q((Oo @ d).square().mean() / 2)}')
print('where the change at calls comes from, share of each matrix (mean over the copies that lost most) | how loose'); d = D[(Gc @ D.T).mean(0).argsort()[:4]].mean(0)
for k, a, b, z in sorted(NM, key=lambda y: float((Gc[:, y[1]:y[2]] @ d[y[1]:y[2]]).mean()))[:9]: print(f'  {k:20s} {tuple(z)} {q((Gc[:, a:b] @ d[a:b]).mean())}')
