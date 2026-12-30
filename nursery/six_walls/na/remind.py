"""The curve of forgetting, and what brings it back (12-30 11:12, seat na ; the founder at 11:05: the forgetting curve, reminding from time to time).
   Two groups: G resting opens the cover, H touching others opens it ; the k-th lives of G and H see and do the same but for that.  The hand is led ALL the time (by lot in between), so neither a posture nor who opens more can carry anything.   Links frozen.
   A life is written as a row of marks:   R  a round: what works, and what does not, the one or the other first by lot, one meal     a number  so many looks of other life, no cover (half food, a quarter rest, a quarter others)     ?  she is asked: a new cover, what first
      reminders, none of which says HOW:   S  the covered thing is seen and touched once, nothing comes     P  the same, then the cover goes off by itself and she eats (the baby sees the mobile move, not how it was moved: Rovee-Collier)
   At every ? two numbers:  the HAND (what works here first, against what does not ; 0 for whoever keeps nothing)  /  what an outsider reads from the sixteen sheets after a tenth of noise (.50 nothing, 1.00 all of it): brought up / still there
   S and P are the same in both groups and say nothing of the way, so whatever the hand gains by them was there and has been BROUGHT BACK.  R after a gap is to be set beside a first R (row 1): what is over is SAVED.      FORM=once: acts done once (the rooms of how2)
   python remind.py SHEET LIVES FILE[:copies] [FILE ..]"""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, own_cpu, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False); ONCE = os.environ.get('FORM') == 'once'
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.8 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b]); flat = getattr(E, 'lists', flat)
t_ = open('../na_check/where_long.py', encoding='utf-8').read(); a, b = t_.index('def told('), t_.index('def one('); exec(t_[a:b])
ROWS = {'one round': 'R ? 8 ? 16 ? 24 ?', 'four at a stretch': 'R R R R ? 8 ? 16 ? 24 ?', 'four, ever further apart': 'R 2 R 5 R 15 R ? 8 ? 16 ? 24 ?', 'four, 24, seen again': 'R R R R 24 ? S ? 8 ? 16 ?', 'four, 24, it opens by itself': 'R R R R 24 ? P ? 8 ? 16 ?', 'four, 24, a round again': 'R R R R 24 ? R ? 8 ? 16 ?', 'one, 24, a round again': 'R 24 ? R ? 8 ? 16 ?'}
W_ = os.environ.get('WAIT', '')      # WAIT=96 (12-30 11:41): birth 4285 loses nothing in 24 looks, so the waits are made longer
if W_: ROWS = {k.replace('24', W_): v for k, v in {'one round': 'R ? 8 ? 16 ? 24 ? 48 ? 96 ? 192 ?', 'four at a stretch': 'R R R R ? 8 ? 16 ? 24 ? 48 ? 96 ? 192 ?', 'four, ever further apart': 'R 2 R 5 R 15 R ? 8 ? 16 ? 24 ? 48 ? 96 ? 192 ?', f'four, {W_}, seen again': f'R R R R {W_} ? S ? 8 ? 40 ?', f'four, {W_}, it opens by itself': f'R R R R {W_} ? P ? 8 ? 40 ?', f'four, {W_}, a round again': f'R R R R {W_} ? R ? 8 ? 40 ?', f'one, {W_}, a round again': f'R {W_} ? R ? 8 ? 40 ?'}.items()}
FOOD_, REST, OTHER, WORKS, FAILS, LOT = range(6); two = 1 if ONCE else 2
ROUND = {0: [(WORKS, 1, i == two - 1) for i in range(two)] + [(FOOD_, 0, 0)] + [(FAILS, 1, 0)] * two + [(FOOD_, 1, 0)], 1: [(FAILS, 1, 0)] * two + [(FOOD_, 1, 0)] + [(WORKS, 1, i == two - 1) for i in range(two)] + [(FOOD_, 0, 0)]}
def one(q, row, seed):
    n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2); same = lambda r: r[:N].repeat(2, *[1] * (r.dim() - 1))
    for k in ('shape', 'colour', 'good', 'bad', 'drain', 'o', 'way', 'NEED', 'store'): setattr(w, k, same(getattr(w, k)))
    plan, asks = [], []      # a look: (what to do, covered, opens) for lives that meet what works first, and for those that meet it last
    for m in row.split():
        if m == 'R': late = same(torch.rand(n, generator=G2, device=DEV) < .5); plan += [(x, y, late) for x, y in zip(ROUND[0], ROUND[1])]
        elif m == 'S': plan += [((FOOD_, 1, 0),) * 2 + (None,)]
        elif m == 'P': plan += [((FOOD_, 1, 0),) * 2 + (None,), ((FOOD_, 1, 1),) * 2 + (None,), ((FOOD_, 0, 0),) * 2 + (None,)]
        elif m == '?': asks.append(len(plan))
        else: plan += [((LOT, 0, 0),) * 2 + (None,)] * int(m)
    T = len(plan); w.sched = torch.zeros(n, T + 1, dtype=torch.bool, device=DEV); st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); out = []
    def ask():
        o = same(torch.rand(n, 3, generator=G2, device=DEV).argsort(1)); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
        f_ = torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2)); p = lambda c, x: ((f_ == x) & (cell == c)).sum() / N; return float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2))), told(st[4][0], cell, .1)
    for t in range(T):
        x, y, late = plan[t]; late = torch.zeros(n, dtype=torch.bool, device=DEV) if late is None else late; pick = lambda j: torch.where(late, int(y[j]), int(x[j])); k, cov, opn = pick(0), pick(1), pick(2); w.shut = cov > 0; w.sched[:, t] = opn > 0
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); _, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); v = same(torch.randint(1, 3, (n,), generator=G2, device=DEV)); u = same(torch.randint(0, 4, (n,), generator=G2, device=DEV))
        k = torch.where(k == WORKS, works, torch.where(k == FAILS, 3 - works, torch.where(k == LOT, torch.where(u == 3, REST, torch.where(u == 2, OTHER, FOOD_)), k))); a = torch.where(k == REST, 3, torch.where(k == FOOD_, w.fd, (w.fd + v) % 3)); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
        for _ in range(asks.count(t + 1)): out.append(ask())
    return out
if __name__ == '__main__':
    print(f'{N} pairs of lives, two sheets, sheet {SHEET}, acts done {"once" if ONCE else "twice"} | at every ? : her hand / still on the sheets', flush=True)
    for x in ARG[2:]:
        x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(y) for y in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
        for m in range(len(th)):
            q = E.named(th[m:m + 1]); print(f"{'/'.join(x.split('/')[-2:])[-34:]} {c[0].split(',')[m] if c else m}")
            for nm, row in ROWS.items(): R = [one(q, row, s) for s in (0, 1000)]; R = [[sum(r[j][k] for r in R) / 2 for k in (0, 1)] for j in range(len(R[0]))]; it = iter(R); print(f'   {nm:30s} ' + ' '.join((lambda v: f'[{v[0]:+.2f}/{v[1]:.2f}]')(next(it)) if m_ == '?' else m_ for m_ in row.split()), flush=True)
