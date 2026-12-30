"""(lead, 12-30 11:16 ; the leak of by_gap.py mended)  EVERY LIFE COUNTS ONCE.  In by_gap.py every cover counted once, so lives whose own habit happens to fit the way of their home opened more covers and were counted more: the births came out at +.10 to +.19 without knowing anything.  Here each life gives the mean of its own covers in a bin, and lives are averaged alike.  Beside it how many of all lives have a cover in that bin.
(first form:)  DOES SHE USE IT AFTER A WHILE, LEFT TO HERSELF?   In her own room (how_gap.py), nobody guides her: what does she do FIRST at a new cover, by how many looks have gone by since the last one gave (small bites meanwhile).
'right' in the lesson's own print counts every look, and most looks in this room are the eating between the covers: it rises when she learns to take the small bites, and says little about HOW.   Here only the first deed at a cover counts:
   TELLS = mean over the three ways of [ share that begins with this way where it IS the way  -  share that begins with it where it is another ]      0 for every habit, order, belly ; 1 for who knows
from the second cover on.   Forgetting curve: TELLS by looks between.
   python -B night/calm/by_gap.py SHEET LIVES LOOKS KIND FILES[:copy,copy] .."""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H, how_gap as GP; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N, T, KIND = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3]; torch.set_grad_enabled(False); BINS = ((0, 2), (3, 8), (9, 20), (21, 99))
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b])
def tells(first, way, life):      # first act, the home's way, which life ; each life once
    if len(first) < 60: return float('nan'), 0
    u, i = life.unique(return_inverse=True); n = torch.zeros(len(u), device=DEV).index_add_(0, i, torch.ones(len(life), device=DEV)); W = torch.zeros(len(u), dtype=torch.long, device=DEV).index_put_((i,), way); s_ = 0.
    for x in range(3): m = torch.zeros(len(u), device=DEV).index_add_(0, i, (first == x).float()) / n; s_ += float(m[W == x].mean() - m[W != x].mean()) / 3
    return s_, len(u)
def free(q, seed):
    g = torch.Generator(device=DEV).manual_seed(SHEET + seed); w = I.WORLDS[KIND](N, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., KIND, N; w.p_lead = 0.; st = J.fresh(1, N, opts=OP); felt = torch.zeros(N, 17, device=DEV); V = lambda x: x[None].float(); last = torch.full((N,), -1, dtype=torch.long, device=DEV); R = []; bel = 0.; asked = torch.zeros(N, dtype=torch.bool, device=DEV)
    for t in range(T):
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg, _, _, st = J.beat(q, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); a = lg.reshape(N, 4).argmax(1); bel += float(store.mean()) / T
        new = w.shut & ~asked; kind = torch.where(a == w.fd, 0, torch.where(a == 3, 1, 2)); ok = new & (last >= 0); R.append(torch.stack([kind[ok], w.way[ok], (t - last)[ok] - 1, w.nth[ok], torch.arange(N, device=DEV)[ok] + N * seed], 1)); asked = asked | w.shut; before = w.nth.clone(); r, e, *_ = w.step(a); fed = w.nth > before; last = torch.where(fed, t, last); asked = asked & ~fed & w.shut; felt = J.felt_of(look, e, a, w.savour.float(), al)
    return torch.cat(R), float(w.nth.float().mean()), bel
for x in ARG[4:]:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(q) for q in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        z_ = [free(E.named(th[m:m + 1]), s) for s in range(2)]; R = torch.cat([y[0] for y in z_]); f_, w_, gap, nth, lf = R.unbind(1); share = [float((f_ == k).float().mean()) for k in range(3)]
        print(f"{'/'.join(x.split('/')[-2:]).replace('.pt', '')[-14:]} {(c[0].split(',')[m] if c else str(m))} | TELLS all {tells(f_, w_, lf)[0]:+.2f} | looks between " + ' '.join(f"{lo}-{min(hi, 30)}: {y[0]:+.2f} ({y[1] / 2 / N:.2f})" for lo, hi in BINS for k in [(gap >= lo) & (gap <= hi)] for y in [tells(f_[k], w_[k], lf[k])]) + f" | begins with again rest other {share[0]:.2f} {share[1]:.2f} {share[2]:.2f} | meals {sum(y[1] for y in z_) / 2:.1f} belly {sum(y[2] for y in z_) / 2:.2f}", flush=True)
