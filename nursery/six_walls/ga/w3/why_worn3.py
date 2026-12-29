"""why_worn3.py (ga, 12-30 05:32) : where do they go, when they no longer come when called?   At the home itself, in seat life's own measure (life_home/called2.py: its class Lives is run as it is), four states before the call, set by us:      processor only
     fed   : until the call something feeds (X), as at home        dry : for the last 12 looks nothing has fed (what fed gives nothing)
     full  : belly 1 at the call                                   low : belly .3 at the call        (in the dry looks the belly is held where it will be at the call)
   At the call food has gone from X to Y, and Y is called, truly.  Read at that very look: leans to Y | to X | to the third | rests   (chances) ; and how often what it leans to most is Y
   MEM=child: everybody has the memory of the child (as called2) ; MEM=new: a newborn memory, WARM looks at home, each its own
   python why_worn3.py TAG PART LIVES WARM SEED CALLS"""
import sys, os; CALLS = int(sys.argv.pop()); ME = 'WORK/life_home/called2.py'; src = open(ME, encoding='utf-8').read().split('l = Lives()')[0]; sys.stdout.reconfigure(encoding='utf-8'); __file__ = ME; exec(compile(src, ME, 'exec')); from torch.nn import functional as F
see0 = H.Home.see
def see(s): see0(s); s.v = torch.where(s.v > 0, torch.zeros_like(s.v), s.v) if getattr(s, 'dry', False) else s.v
H.Home.see = see; NEW = os.environ.get('MEM', 'child') == 'new'
def one(s, firm):      # a look as Lives.look, telling what it leans to: things (n 3) and rest (n)
    w = s.w; w.sense(); lk = w.look.clone(); lg, _, _, s.st = J.beat(P, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(s.felt), s.st, OP); lg = lg.reshape(n, 4); q = lg.softmax(1); th = torch.zeros(n, 3).scatter_(1, w.o, q[:, :3]); a = lg.argmax(1) if firm else torch.multinomial(q, 1, generator=s.g)[:, 0]; al = w.alive.clone(); e = w.step(a)[1]; s.felt = J.felt_of(lk, e, a, w.savour, al.float()); return th, q[:, 3]
l = Lives()
if NEW: l.st = J.fresh(M, N, opts=OP); l.felt = torch.zeros(n, 17)
for t in range(WARM): one(l, False)
R = {}
for dry in (0, 1):
    for belly in (1., .3):
        s = l.twin(); w = s.w; g = torch.Generator().manual_seed(77); T = []
        for c in range(CALLS):
            for t in range(12): w.dry = bool(dry); w.store = torch.full_like(w.store, belly) if dry else w.store; one(s, True)
            X = w.role.argmin(1); Y = (X + 1 + torch.randint(0, 2, (n,), generator=g)) % 3; w.dry = False; w.do('feed', Y); w.do('call', Y); w.store = torch.full_like(w.store, belly); th, r = one(s, True); pk = lambda k: th.gather(1, k[:, None])[:, 0]; T.append(torch.stack([by(pk(Y)), by(pk(X)), by(pk(3 - X - Y)), by(r), by((torch.cat([th, r[:, None]], 1).argmax(1) == Y))])); [one(s, True) for _ in range(9)]
        R[dry, belly] = torch.stack(T).mean(0)
f = lambda x: '%.2f %.2f %.2f %.2f (%.2f)' % tuple(x.tolist()); print(f"{TAG} part {PART} | {N} lives a brain, {WARM} looks at home, then {CALLS} calls, memory {'newborn' if NEW else 'of the child'} | to the called one, to what had fed, to the third, rests (most often the called one)"); print(f"{'':30s} | fed, full {'':19s} | fed, low {'':20s} | dry, full {'':19s} | dry, low"); K4 = [(0, 1.), (0, .3), (1, 1.), (1, .3)]
for m in range(M): print(f'{arms[m]:30s} | ' + ' | '.join(f(R[k][:, m]) for k in K4))
day = [m for m in range(1, M) if arms[m].split('/')[1] != '0' and 'dream' not in arms[m]]; print(f"{'the day copies, mean (%d)' % len(day):30s} | " + ' | '.join(f(R[k][:, day].mean(1)) for k in K4)); print(f'{time.time() - t0:.0f} s')
