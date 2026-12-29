"""seat life, 12-30 02:45, on home_room.py.  Processor only.  Copies that learn at home rest more and more (only1).  Is that a child that lies down because its belly is full, or one that has lost what it could?
Every brain of TAG at PART (and first the child as it is) gets the SAME memory, belly and moment, those of the safe copy, so that only the links differ.  It lives WARM looks in the lifted home without naps, then somebody comes: every ten looks the food is moved and its name called, truly, 24 times.
Asked: does it go to the called thing at once, or rest, or go elsewhere?  Once with the belly as it is, once with the belly at .3 at every call.  Each by the die of its own leanings and by the strongest leaning.
python called.py TAG PART LIVES WARM SEED"""
import sys, os, time; TAG, PART, N, WARM, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H
torch.set_num_threads(int(os.environ.get('THREADS', 3))); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P0 = J.load([Z['brain']]); t0 = time.time()
B = torch.load(f'{HERE}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = ['as it is'] + list(torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); assert len(B) == M - 1 and set(B[0]) <= set(P0) , (len(B), M, set(B[0]) ^ set(P0)); P = {k: torch.cat([P0[k].float()] + [(b[k] if k in b else P0[k][0]).float()[None] for b in B]) for k in P0}; n = M * N
def go(die, belly, polite=False):      # polite: lives by the die, but while somebody is there it does what it leans to most
    w = I.WORLDS['^'](n, torch.Generator().manual_seed(SEED), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(n, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(n, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(n, 1); st = tuple(x.repeat(M, N, *[1] * (x.dim() - 2)) for x in Z['st']); felt = Z['felt'].repeat(n, 1); g, g2 = torch.Generator().manual_seed(SEED + 1), torch.Generator().manual_seed(77); ev = lambda x: x.view(M, N, *x.shape[1:]).float(); by = lambda x: x.float().view(M, N).mean(1); S = torch.zeros(3, M); R = []; firm = False
    def look():
        nonlocal st, felt
        w.sense(); lk = w.look.clone(); lg, _, _, st = J.beat(P, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); lg = lg.reshape(n, 4); a = torch.multinomial(lg.softmax(1), 1, generator=g)[:, 0] if die and not firm else lg.argmax(1); food = w.role.argmin(1); e = w.step(a)[1]; felt = J.felt_of(lk, e, a, w.savour, torch.ones(n)); return torch.stack([by(I.whole(w.store)), by(w.met == food), by(w.met < 0)])
    for t in range(WARM): S += look()
    firm = polite
    for c in range(24):
        new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (n,), generator=g2)) % 3; w.do('feed', new); w.do('call', new); w.store = torch.full_like(w.store, belly) if belly else w.store; look(); R.append(torch.stack([by(w.met == new), by(w.met < 0)])); [look() for _ in range(9)]
    return S / WARM, torch.stack(R)[1:].mean(0)
print(time.strftime('%F %T'), TAG, 'part', PART, N, 'lives a brain,', WARM, 'looks before the visitor', flush=True); T = {}
for die in (True, False):
    for belly in (0, .3): T[die, belly] = go(die, belly)
T['polite'] = go(True, 0, True)
print(f"{'':28s} | by the die: belly, on food, rest | called: right, rest | called hungry: right, rest || by the strongest: belly, on food, rest | called: right, rest | called hungry: right, rest || lives by the die, called by the strongest: right, rest")
for m, a in enumerate(arms):
    print(f'{a:28s} | ' + ' || '.join(f"{' '.join('%.3f' % float(x[m]) for x in T[d, 0][0])} | {' '.join('%.2f' % float(x[m]) for x in T[d, 0][1])} | {' '.join('%.2f' % float(x[m]) for x in T[d, .3][1])}" for d in (True, False)) + f" || {' '.join('%.2f' % float(x[m]) for x in T['polite'][1])}", flush=True)
print(f'{time.time() - t0:.0f} s')
