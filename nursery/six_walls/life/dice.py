"""seat life, 12-30 02:35, on home_room.py.  Processor only, one program, from the safe copy (maker/life_now.pt).  Two questions of the lead:
1  the child at home always does what it leans to most.  To learn it must now and then try what it leans to less (a die thrown by its own leanings).  What does the die alone cost: belly, harm, calls?
2  why did two of us find .94 and .87 for the calls in the home as it is?  The visitor of the one began one look after a nap, that of the other six looks after.  Here the first call comes 1, 6, 30, 150 or 299 looks after the nap.
Flocks side by side: home '^' without naps (as the keeper makes it), home '_' with naps; each by the strongest leaning / by the die.  HOURS lived, then the visitor: food moved and truly called every ten looks, 24 times.
python dice.py HOURS COPIES SEED"""
import sys, os, time; sys_next = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'next'); HRS, N, SEED = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); os.chdir('WORK/nursery'); sys.path[:0] = [sys_next, 'fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, home_room as H, plain_5 as J, infant2 as I; assert H.__file__.startswith(sys_next)
torch.set_num_threads(3); torch.set_grad_enabled(False); OP = 1901858568; Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); t0 = time.time()
def home(kind, n, seed, **k):
    w = I.WORLDS[kind](n, torch.Generator().manual_seed(seed), True); w.floor, w.harm = .2, 1.; w.role, w.o, w.store = (Z[x].repeat(n, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); w.mean = Z['mean'][None].repeat(n, 1, 1); w.heard = torch.tensor(Z['heard'])[None].repeat(n, 1); [setattr(w, a, b) for a, b in k.items()]; return w
class Life:      # a flock in one home
    def __init__(s, kind, n, seed, die, **k): s.w, s.n, s.die = home(kind, n, seed, **k), n, die; s.st, s.felt = tuple(x.repeat(1, n, *[1] * (x.dim() - 2)) for x in Z['st']), Z['felt'].repeat(n, 1); s.g = torch.Generator().manual_seed(seed + 1); s.sum = torch.zeros(5)
    def look(s):
        w, n = s.w, s.n; ev = lambda x: x.view(1, n, *x.shape[1:]).float(); w.sense(); s.st = H.napped(s.st, w.nap[None]); look = w.look.clone(); lg, _, _, s.st = J.beat(P, ev(look), ev(w.store), ev(w.lamp), ev(w.sound), ev(s.felt), s.st, OP); lg = lg.reshape(n, 4); a = torch.multinomial(lg.softmax(1), 1, generator=s.g)[:, 0] if s.die else lg.argmax(1); food, harm = w.role.argmin(1), w.role.argmax(1); e = w.step(a)[1]; s.felt = J.felt_of(look, e, a, w.savour, torch.ones(n)); s.sum += torch.stack([I.whole(w.store).float().mean(), (w.met == food).float().mean(), (w.met == harm).float().mean(), (w.met < 0).float().mean(), torch.tensor(1.)]); return w.met
    def twin(s, haz=None): t = object.__new__(Life); t.__dict__.update(s.__dict__); w = object.__new__(type(s.w)); w.__dict__.update({k: v.clone() if torch.is_tensor(v) else v for k, v in s.w.__dict__.items()}); g = torch.Generator(); g.set_state(s.w.g.get_state()); w.g = g; t.w, t.st, t.felt = w, tuple(x.clone() for x in s.st), s.felt.clone(); t.g = torch.Generator().manual_seed(SEED + 9); t.sum = torch.zeros(5); return t
def visit(l, calls=24):
    g = torch.Generator().manual_seed(77); R = []
    for c in range(calls):
        old = l.w.role.argmin(1); new = (old + 1 + torch.randint(0, 2, (l.n,), generator=g)) % 3; l.w.do('feed', new); l.w.do('call', new); R.append((l.look() == new).float()); [l.look() for _ in range(9)]
    R = torch.stack(R); by = R[1:].mean(0); return f"1st {float(R[0].mean()):.2f}, 2nd-6th {float(R[1:6].mean()):.2f}, 7th-12th {float(R[6:12].mean()):.2f}, 13th-24th {float(R[12:].mean()):.2f} | from the 2nd on {float(by.mean()):.3f} (standard error over copies {float(by.std() / l.n ** .5):.3f})"
T = int(HRS * 3600) // 300 * 300
for kind, name in (('^', "'^' no naps"), ('_', "'_' naps")):
    for die in (False, True):
        l = Life(kind, N, SEED, die, **({'DOOR': True, 'NAP': 0} if kind == '^' else {})); [l.look() for _ in range(T)]; b = l.sum / l.sum[4]; tag = f"{name:12s} {'by the die     ' if die else 'by the strongest'}"
        print(f"{tag} | {HRS} hours, {N} copies: belly {float(b[0]):.3f}, on what feeds {float(b[1]):.3f}, on what harms {float(b[2]):.4f}, rest {float(b[3]):.3f}, when food has run out the first other thing is the food {float(l.w.hit.sum() / l.w.asked.sum().clamp(min=1)):.3f} | {time.time() - t0:.0f} s", flush=True)
        if kind == '^': print(f'   {tag} | the visitor: {visit(l.twin())}', flush=True)
        else:      # the last look lived was quiet look T-1 of the home's own count: go on to the next nap, and begin so many looks after it
            while not bool(l.w.nap.any()): l.look()
            at = 1
            for ph in (1, 6, 30, 150, 299):
                while at < ph: l.look(); at += 1
                print(f'   {tag} | first call {ph:3d} looks after a nap: {visit(l.twin())}', flush=True)
print(f'{time.time() - t0:.0f} s')
