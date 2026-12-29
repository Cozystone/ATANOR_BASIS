"""seat life, 12-30 03:50, from called.py.  Processor only.  The calls of copies that learn, as they will meet them at home (home3.py): the child lives by the die of its leaning; from the moment somebody speaks it does what it leans to most, for ten looks.
Every brain of TAG at PART, and first the child as it is, gets the SAME memory, belly and moment (maker/life_now.pt), so that only the links differ.  WARM looks at home, then a visitor: food is moved and its name called, truly, every ten looks, 24 times.
  at home      right at once: the first call | from the second on | rests instead       hungry: the same with the belly at .3 at every call
  from outside the last 64 looks before the first call were lived in a room of childhood; it is fetched home by the call: only the first call is new here, 4 kinds of room
  made to point   what it leans to most among the three things is the one called: what it knows, whether it goes or rests
  always lot   the same visitor when it lives by the die through the calls too
python called2.py TAG PART LIVES WARM SEED"""
import sys, os, time; TAG, PART, N, WARM, SEED = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
torch.set_num_threads(int(os.environ.get('THREADS', 4))); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P0 = J.load([Z['brain']]); t0 = time.time()
B = torch.load(f'{HERE}/{TAG}/d{PART}.pt', map_location='cpu', weights_only=False); arms = ['as it is'] + list(torch.load(f'{HERE}/{TAG}/now.pt', map_location='cpu', weights_only=False)['arms']); M = len(arms); P = {k: torch.cat([P0[k].float()] + [(b[k] if k in b else P0[k][0]).float()[None] for b in B]) for k in P0}; n = M * N; ev = lambda x: x.view(M, N, *x.shape[1:]).float(); by = lambda x: x.float().view(M, N).mean(1)
class Lives:
    def __init__(s): s.w = w = I.WORLDS['^'](n, torch.Generator().manual_seed(SEED), True); w.floor, w.harm, w.NAP = .2, 1., 0; w.role, w.o, w.store = (Z[x].repeat(n, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(n, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(n, 1); s.st = tuple(x.repeat(M, N, *[1] * (x.dim() - 2)) for x in Z['st']); s.felt = Z['felt'].repeat(n, 1); s.g = torch.Generator().manual_seed(SEED + 1)
    def twin(s):
        t = object.__new__(Lives); w = object.__new__(type(s.w)); w.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in s.w.__dict__.items()}); w.g = torch.Generator(); w.g.set_state(s.w.g.get_state()); t.w, t.st, t.felt, t.g = w, tuple(x.clone() for x in s.st), s.felt.clone(), torch.Generator().manual_seed(SEED + 9); return t
    def look(s, firm, w=None):
        w = w or s.w; w.sense(); lk = w.look.clone(); z = lambda k, *d: getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(n, *d); al = w.alive.clone(); lg, _, _, s.st = J.beat(P, ev(lk), ev(w.store), ev(z('lamp')), ev(z('sound', 8)), ev(s.felt), s.st, OP); lg = lg.reshape(n, 4); s.top = w.o.gather(1, lg[:, :3].argmax(1)[:, None])[:, 0] if hasattr(w, 'met') else None; a = lg.argmax(1) if firm else torch.multinomial(lg.softmax(1), 1, generator=s.g)[:, 0]; r, e, *_ = w.step(a); s.felt = J.felt_of(lk, e, a, w.savour if hasattr(w, 'savour') else r, al.float())
    def visit(s, belly=0, firm=True, calls=24):
        g = torch.Generator().manual_seed(77); R = []
        for c in range(calls):
            w = s.w; new = (w.role.argmin(1) + 1 + torch.randint(0, 2, (n,), generator=g)) % 3; w.do('feed', new); w.do('call', new); w.store = torch.full_like(w.store, belly) if belly else w.store; s.look(firm); R.append(torch.stack([by(w.met == new), by(w.met < 0), by(s.top == new)])); [s.look(firm) for _ in range(9)]
        R = torch.stack(R); return R[0, 0], R[1:, 0].mean(0) if calls > 1 else R[0, 0], R[1:, 1].mean(0) if calls > 1 else R[0, 1], R[1:, 2].mean(0) if calls > 1 else R[0, 2]
l = Lives(); S = torch.zeros(3, M)
for t in range(WARM): f = l.w.role.argmin(1); l.look(False); S += torch.stack([by(I.whole(l.w.store)), by(l.w.met == f), by(l.w.met < 0)])
home, hungry, lot = l.twin().visit(), l.twin().visit(.3), l.twin().visit(firm=False); outs = []
for i, k in enumerate('8GyN'):
    q = l.twin(); w = I.WORLDS[k](n, torch.Generator().manual_seed(SEED + 20 + i), False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, 1, q.w.store.clone(); [q.look(False, w) for _ in range(64)]; q.w.store = w.store.clone(); outs.append(q.visit(calls=1)[0])
print(time.strftime('%F %T'), TAG, 'part', PART, '|', N, 'lives a brain,', WARM, 'looks at home first'); print(f"{'':28s} | living: belly on-food rest | polite: 1st call, later, rests, made to point | hungry: the same | fetched from outside: 1st call (rooms 8 G y N) | always by the die: later rests"); f = lambda *x: ' '.join('%.2f' % float(v) for v in x)
for m, a in enumerate(arms): print(f"{a:28s} | {float(S[0, m] / WARM):.3f} {f(S[1, m] / WARM, S[2, m] / WARM)} | {f(*[x[m] for x in home])} | {f(*[x[m] for x in hungry])} | {f(sum(o[m] for o in outs) / 4)} ({f(*[o[m] for o in outs])}) | {f(lot[1][m], lot[2][m])}", flush=True)
print(f'{time.time() - t0:.0f} s')
