"""How long, and on which of the sixteen sheets, does it stay written how it is got here? (12-30 11:05, seat na, asked by the lead.)
   As where_held.py with ORDER=lot (four led rounds, what works first or last by lot ; G resting works, H touching others works ; the k-th lives of G and H see and do the same), but then the hand is led for 192 looks of other life and an outsider reads after 0 8 24 48 96 192.
   READ: a line through one half of the lives tried on the other half (.50 = nothing there).  Our reading, no part of her.
   Two things where_held.py did not ask, and which could make its .98 mean less than it says:
     SIZE   the lives are free of noise, so a trace of a millionth could be read.  '+10%' : the same reading after noise of a tenth of the sheet's own typical size (root mean square over cells and lives) has been laid on every number ; what is still read then is large enough for links to use
     MIXED  (11:16) the sheets do not speak to her one by one: what comes up is added up, each sheet as loud as it is trusted for FOOD (twelve numbers a choice, the pairs' voice with them) ; is it still there after that?  If not, the wall is the mixing
     ASKED  a thing may stand on a sheet and never come up.  At a new cover she asks every sheet with her own key about each of her four choices ; read from what COMES UP (twelve numbers a sheet) for resting, for the others, for the food.  If it is there, only the links behind the asking are missing ; if it is on the sheet and not here, the key is
   MEAN=lot : between, half food, a quarter rest, a quarter the others ;  MEAN=eat : she only eats (the lead 10:59: that is what wipes her use)
   python where_long.py SHEET LIVES FILE[:copies] [FILE ..]"""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, own_cpu, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False); MEAN = os.environ.get('MEAN', 'lot'); GAPS = [int(x) for x in os.environ.get('GAPS', '0,8,24,48,96,192').split(',')]
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.8 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b]); flat = getattr(E, 'lists', flat)
CAUGHT = []; e0 = torch.einsum
def catch(eq, *a, **k):
    r = e0(eq, *a, **k)
    if eq in ('mngqc,mnkgc->mngkq', 'mnkg,mngqc,mnkgc->mnkq', 'mnkg,mngkq->mnkq'): CAUGHT.append((eq, r))
    return r
torch.einsum = catch
def told(x, cell, noise=0.):
    n = x.shape[0]; N_ = n // 2; x = x.reshape(n, -1).float()
    if noise: x = x + noise * x.square().mean().sqrt() * torch.randn(x.shape, generator=torch.Generator(device=x.device).manual_seed(5), device=x.device)
    x = x - x.mean(0); s_ = x.std(0); x = x / s_.clamp(min=1e-6 + 1e-4 * float(s_.max())); y = torch.where(cell == 0, 1., -1.).double(); k = torch.arange(n, device=x.device) % N_; r = []
    for a in (k < N_ // 2, k >= N_ // 2): t, v = a, ~a; Kt = (x[t] @ x[t].T / x.shape[1]).double(); w = torch.linalg.solve(Kt + .3 * torch.eye(int(t.sum()), device=x.device, dtype=Kt.dtype), y[t]); r.append((((x[v] @ (x[t].T @ w.float())) / x.shape[1]).sign() == y[v]).double().mean())
    return float(sum(r) / 2)
def one(q, seed, rounds=4):
    other = max(GAPS); n = 2 * N; cell = torch.arange(n, device=DEV) // N; g = torch.Generator(device=DEV).manual_seed(SHEET + 31 + seed); G2 = torch.Generator(device=DEV).manual_seed(SHEET + 37 + seed); w = I.WORLDS['㋐'](n, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., '㋐', n; i = w.i; V = lambda x: x[None].float(); works = torch.where(cell == 0, 1, 2); same = lambda r: r[:N].repeat(2, *[1] * (r.dim() - 1))
    for k in ('shape', 'colour', 'good', 'bad', 'drain', 'o', 'way', 'NEED', 'store'): setattr(w, k, same(getattr(w, k)))
    w.sched = torch.zeros(n, 6 * rounds + other + 2, dtype=torch.bool, device=DEV); late = same(torch.rand(n, rounds, generator=G2, device=DEV) < .5); [w.sched.__setitem__((torch.arange(n, device=DEV), torch.where(late[:, j], 6 * j + 4, 6 * j + 1)), True) for j in range(rounds)]; st = J.fresh(1, n, opts=OP); felt = torch.zeros(n, 17, device=DEV); out = {}
    def ask(when):
        o = same(torch.rand(n, 3, generator=G2, device=DEV).argsort(1)); see = torch.cat([w.shape[i[:, None], o], w.colour[i[:, None], o]], 2); CAUGHT.clear(); a = J.beat(q, V(see), V(torch.full((n,), .5, device=DEV)), V(torch.ones(n, device=DEV)), V(torch.zeros(n, 8, device=DEV)), V(torch.zeros(n, 17, device=DEV)), tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)
        f_ = torch.where(a == 3, 1, torch.where(a == (o == 0).float().argmax(1), 0, 2)); p = lambda c, x: ((f_ == x) & (cell == c)).sum() / N; out[when, 'HAND'] = float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2))); got = {}; [got.setdefault(e_, r_[0]) for e_, r_ in CAUGHT]; up = got['mngqc,mnkgc->mngkq']; mix = got['mnkg,mngqc,mnkgc->mnkq'] + got['mnkg,mngkq->mnkq']; at = lambda x: (o == x).float().argmax(1); c = {'resting': up[:, :, 3], 'the others': torch.cat([up[i, :, at(1)], up[i, :, at(2)]], 2), 'the food': up[i, :, at(0)]}; Sb = st[4][0]; mx = {'resting': mix[:, 3], 'the others': torch.cat([mix[i, at(1)], mix[i, at(2)]], 1)}
        for nm, x in {'the core': st[0][0], 'the two old sheets': st[1][0], 'the sixteen sheets': Sb, **{f'COMES UP for {k}': v for k, v in c.items()}, 'COMES UP for all four': torch.cat([v.reshape(n, -1) for v in c.values()], 1), **{f'MIXED BY TRUST, for {k}': v for k, v in mx.items()}, 'MIXED BY TRUST, for both': torch.cat(list(mx.values()), 1)}.items(): out[when, nm] = (told(x, cell), told(x, cell, .1))
        for s in range(Sb.shape[1]): out[when, f'sheet {s:2d}'] = (told(Sb[:, s], cell), told(Sb[:, s], cell, .1)); out[when, f'COMES UP, sheet {s:2d}'] = (told(torch.cat([v[:, s].reshape(n, -1) for v in c.values()], 1), cell), told(torch.cat([v[:, s].reshape(n, -1) for v in c.values()], 1), cell, .1))
    for t in range(6 * rounds + other):
        if t >= 6 * rounds: w.shut = torch.zeros_like(w.shut)
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); _, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); ph = t % 6; v = same(torch.randint(1, 3, (n,), generator=G2, device=DEV)); u = same(torch.randint(0, 4, (n,), generator=G2, device=DEV))
        k = (torch.where(late[:, t // 6] == (ph > 2), works, 3 - works) if ph in (0, 1, 3, 4) else torch.zeros_like(works)) if t < 6 * rounds else torch.zeros_like(works) if MEAN == 'eat' else torch.where(u == 3, 1, torch.where(u == 2, 2, 0)); a = torch.where(k == 1, 3, torch.where(k == 0, w.fd, (w.fd + v) % 3)); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)
        if t + 1 - 6 * rounds in GAPS: ask(t + 1 - 6 * rounds)
    return out, float(w.alive.float().mean())
print(f'{N} pairs of lives, sheet {SHEET}, between: {MEAN} | looks of other life since: ' + ' '.join(map(str, GAPS)) + ' | first as it stands, then with a tenth of noise', flush=True)
for x in ARG[2:]:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(y) for y in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        q = E.named(th[m:m + 1]); R, alive = one(q, 0); f = lambda nm, k: ' '.join('%4.2f' % R[g_, nm][k] for g_ in GAPS); print(f"{'/'.join(x.split('/')[-2:])[-34:]} {c[0].split(',')[m] if c else m} | alive at the end {alive:.2f} | her HAND uses it: " + ' '.join(f"{R[g_, 'HAND']:+.2f}" for g_ in GAPS), flush=True); keep = (q['gate.bias'][0, 1] + q['bank.pace'][0, 1]).sigmoid() if 'gate.bias' in q else q['bank.pace'][0, 1].sigmoid(); ear = q['bank.ear'][0].sigmoid()
        for nm in ['the core', 'the two old sheets', 'the sixteen sheets'] + [k for k in dict.fromkeys(y for _, y in R) if k.startswith('COMES UP for') or k.startswith('MIXED')]: print(f'   {nm:26s} {f(nm, 0)}  |  {f(nm, 1)}')
        for s in range(ear.shape[1]): print(f'   sheet {s:2d}  kept a look {float(keep.reshape(-1)[s]):.3f}, ears thing place lamp sound before ' + ' '.join('%.1f' % float(y) for y in ear[:, s]) + f"  ON IT {f(f'sheet {s:2d}', 0)}  |  {f(f'sheet {s:2d}', 1)}   COMES UP {f(f'COMES UP, sheet {s:2d}', 0)}  |  {f(f'COMES UP, sheet {s:2d}', 1)}", flush=True)
