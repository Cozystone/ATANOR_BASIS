"""Where does she hold how it is got here? (12-30 10:20, seat na, for the lead's wall 1.)   Transplant: just before she is asked, one part of what she holds in mind is exchanged between the k-th life of G (resting works) and the k-th of H (touching others works) ; everything else stays her own.  Where the answer lies, there it goes along: the count turns round (+k becomes -k).  Where it does not lie, nothing changes.
   Two groups, rounds and the two moments of asking as in guided_paid.py (what worked, against what failed).      python where_held.py SHEET LIVES FILE:copy[,copy] [FILE:copy ..]"""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False)
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b])
def parts(st): return dict({'the core (what she thinks now)': [0], 'the two old sheets': [1], 'the last scene, where acts led': [2, 3], 'the sixteen sheets': [4], 'how much each sheet is trusted': [5]}, **({'the rest': list(range(6, len(st)))} if len(st) > 6 else {}), **{'all of it': list(range(len(st)))})
def one(q, seed, rounds=4, other=8):
    n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2); sw = (i + N) % n; same = lambda r: r[:N].repeat(2, *[1] * (r.dim() - 1))
    for k in ('shape', 'colour', 'good', 'bad', 'drain', 'o', 'way', 'NEED', 'store'): setattr(w, k, same(getattr(w, k)))      # the k-th life of G and of H see the same things: only what worked differs
    w.sched = torch.zeros(n, 6 * rounds + other + 1, dtype=torch.bool, device=DEV); w.sched[:, [6 * j + 1 for j in range(rounds)]] = True; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); out = {}
    def ask(when):
        o = same(torch.rand(n, 3, generator=G2, device=DEV).argsort(1)); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2)
        for nm, js in {'her own': [], **parts(st)}.items():
            s_ = tuple(x[:, sw].clone() if j in js else x.clone() for j, x in enumerate(st)); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), s_, OP)[0].reshape(n, 4).argmax(1)
            f_ = torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2)); p = lambda c, x: ((f_ == x) & (cell == c)).sum() / N; out[when, nm] = float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2)))
    for t in range(6 * rounds + other):
        if t >= 6 * rounds: w.shut = torch.zeros_like(w.shut)
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); _, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); ph = t % 6; v = same(torch.randint(1, 3, (n,), generator=G2, device=DEV)); u = same(torch.randint(0, 4, (n,), generator=G2, device=DEV))
        k = (works if ph < 2 else 3 - works if ph in (3, 4) else torch.zeros_like(works)) if t < 6 * rounds else torch.where(u == 3, 1, torch.where(u == 2, 2, 0)); a = torch.where(k == 1, 3, torch.where(k == 0, w.fd, (w.fd + v) % 3)); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
        if t < 6 * rounds and ph in (2, 5) and t // 6 + 1 in (1, rounds): ask(('fed' if ph == 2 else 'failed', t // 6 + 1))
    ask(('later', other)); return out
for x in ARG[2:]:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(q) for q in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        R = one(E.named(th[m:m + 1]), 0); whens = list(dict.fromkeys(k for k, _ in R)); print(f"{'/'.join(x.split('/')[-2:])} {c[0].split(',')[m] if c else m} | exchanged | " + ' | '.join(f"{'just after the meal' if k[0] == 'fed' else 'just after the failure' if k[0] == 'failed' else 'after other life of looks'} {k[1]}" for k in whens)); [print(f'   {nm:34s} ' + ' '.join(f'{R[k, nm]:+.2f}' for k in whens), flush=True) for nm in dict.fromkeys(y for _, y in R)]
