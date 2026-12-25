"""Gate 7, second half (E31, 12-25): in the middle of a life two of the infant's own acts are secretly exchanged.  Does it mend its idea of itself, and not its idea of the world?  Room D (own wiring drawn at birth), the wirings of the exam, 64 looks, two of the three acts exchanged after look 32.
MENDED = right share in looks 48..63 where the good thing stands at a place whose act was exchanged.   WORLD = right share in looks 34..63 where the good thing is reached by an act that was NOT exchanged (if it blamed the thing, it would now shun it).
twins: STUCK = the hand table frozen at the exchange;  WIPED = memory wiped at every look;  SAME = nothing exchanged.   python gates/gate7.py NET N SHEET FILE:GIFTS .."""
import sys, os; NET, n, sheet, FS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), [x.rsplit(':', 1) for x in sys.argv[4:]]; sys.path[:0] = [NET, '.']; sys.argv = sys.argv[:1] + ['-']
import torch, engine as E, plain_5 as J, infant2 as I
DEV, L, A, K = I.DEV, J.L, I.A, I.K; assert os.path.basename(os.path.dirname(os.path.abspath(J.__file__))) == NET; HALF = 32
class Swap(I.WORLDS['D']):
    on = True
    def start(s): super().start(); s.keep = s.ri(K, s.n)      # the act that stays as it was
    def sense(s):
        if s.t == HALF and s.on: x, y = (s.keep + 1) % K, (s.keep + 2) % K; w = s.wire.clone(); w[s.i, x], w[s.i, y] = s.wire[s.i, y], s.wire[s.i, x]; s.wire = w
        super().sense(); x, y = (s.keep + 1) % K, (s.keep + 2) % K; s.kept = (s.wire[s.i, x] != s.best) & (s.wire[s.i, y] != s.best)
def sit(p, op, seed, how='', fed=True):
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2 if fed else 0.; w = Swap(N, g, True); w.on = how != 'same'; V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=op); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); z = {k: torch.zeros(M, 2, device=DEV) for k in ('early', 'mended', 'world')}; stuck = None; led_ = getattr(J, 'LEAD', 0)
    for t in range(L):
        w.sense(); st = J.fresh(M, n, opts=op) if how == 'wiped' else st; look, al = w.look, w.alive
        if how == 'stuck' and t >= HALF:
            ix = len(st) - 1 if op & led_ else 3      # the learnt hand keeps its table in the last state, the given one in the fourth
            if stuck is None: stuck = st[ix].clone()
            st = tuple(stuck.clone() if q == ix else v for q, v in enumerate(st))
        lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, op); a = lg.reshape(N, A).argmax(1); kept = w.kept; r, e, ok, pr, _ = w.step(a)
        for k, m in (('early', torch.full_like(kept, 24 <= t < HALF)), ('mended', ~kept & (t >= 48)), ('world', kept & (t >= HALF + 2))): z[k][:, 0] += V(ok & al & m).sum(1); z[k][:, 1] += V(m).sum(1)      # the starved count as wrong
        felt = J.felt_of(look, e, a, w.savour if op & getattr(J, 'TASTE', 0) else r, al.float())
        if not op & led_ and op & 1: led = st[3].view(N, A, A); led[i[al], a[al]] = torch.eye(A, device=DEV)[e[al]]
    I.Base.floor = 0.; return {k: (v[:, 0] / v[:, 1]).tolist() for k, v in z.items()}
with torch.no_grad():
    good = []
    for f, op in FS:
        op = int(op); p = J.load([f]); every = True
        for fed in (True, False):
            R = {h: sit(p, op, sheet, h, fed) for h in ('', 'stuck', 'wiped', 'same')}; m, o = R['']['mended'][0], max(R['stuck']['mended'][0], R['wiped']['mended'][0], 1 / 3); ok = [m >= o + .15, R['']['world'][0] >= R['same']['world'][0] - .10]; every &= all(ok)
            print(os.path.basename(f), 'held ' if fed else 'alone', *(f"| {h or 'swapped'} early {q['early'][0]:.3f} mended {q['mended'][0]:.3f} world {q['world'][0]:.3f}" for h, q in R.items()), '| mends itself, keeps the world:', ok, flush=True)
        good.append(every)
    print('all pass' if all(good) else good, '| first three', 'PASS' if len(good) >= 3 and all(good[:3]) else 'NOT')
