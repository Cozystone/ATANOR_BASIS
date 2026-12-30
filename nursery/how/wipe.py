"""(lead, 12-30 10:52)  WHAT WIPES IT?   The copy that has learnt HOW (how1/d40, copy 0) knows it after two covers and has lost it nine looks later.  Does it fade by itself, or is it written over by what she does meanwhile?
People: Jenkins & Dallenbach 1924 (little is lost where nothing happens), Dewar 2012 (ten quiet minutes after learning, and it is still there after a week), McGeoch 1932 (time by itself explains nothing, what happens in it does).
na's ruler as it is (guided_paid.py: what WORKED against what did not, eight rounds, then so many looks with nothing covered, and a new cover laid before her only to see what she would do first).  Only what fills the time differs, the same for both groups:
   lot     the hand led by lot (as in the ruler)
   eats    she touches only the thing that feeds       no rest and no touch of another: neither of the two deeds she has to keep apart is done meanwhile
   rests   she only rests                              one of the two deeds, over and over, with nothing coming of it
   others  she only touches the others                 the other one
   quiet   nothing seen, nothing done, nothing felt    time goes by and that is all
   python -B night/calm/wipe.py SHEET LIVES FILES[:copy,copy] ..
LINES, before it was run: 'quiet' or 'eats' after 24 looks at least .5 of what it was at once -> it is WRITTEN OVER, and the cure is to bind the deed to the place where it was done (a cover), so that a rest elsewhere does not touch it.   Both under .2 -> it FADES by itself, and the cure is where it is held.   I expect: written over, 6 in 10.
FIRST READING (10:49): neither line.  Of .97 at once there is left after 24 looks: hand by lot .00, she only EATS -.10, only rests .38, only touches others .62, quiet .31 (.90 after 8).  What takes it away is not the same deed done elsewhere, it is eating.
Then a second question (10:55), for eating need not wipe anything: it may only make her reach straight for the thing that has just fed her (babies do that too: they know, and reach where it was; Diamond 1990, Munakata 1998).  So beside na's count two more:
   between   if she had to choose between the two deeds only, does she take the one that worked?  (rest rather than another, among those for whom resting works, less among the others: 0 for every habit, 1 for who has kept it)
   straight  how many reach first for the food itself
LINE: 'between' after 24 looks of eating at least half of what it is at once -> she still HAS it, and what is missing is to hold back the hand ; under .2 -> it is really gone."""
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H; I, E, J, DEV = Y.I, Y.E, Y.J, Y.DEV; OP = gift.OP; SHEET, N = int(ARG[0]), int(ARG[1]); torch.set_grad_enabled(False); COVERS, GAPS, FILL = 8, tuple(int(x) for x in os.environ.get('LATER', '4,8,16,24,48,96').split(',')), ['lot']
if str(DEV) != 'cpu': torch.cuda.set_per_process_memory_fraction(1.6 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
t_ = open('../na_check/guided_paid.py', encoding='utf-8').read(); a, b = t_.index('def flat(z):'), t_.index('def count(first, cell):'); exec(t_[a:b]); a, b = t_.index('def paid('), t_.index("if '-minds' in ARG:"); s_ = t_[a:b]
def one(x, y):
    global s_
    assert s_.count(x) == 1, (s_.count(x), x[:70]); s_ = s_.replace(x, y)
one("a = torch.where(u == 3, 3, torch.where(u == 2, (w.fd + v) % 3, w.fd)) if led else lg.reshape(n, 4).argmax(1)", "f0 = FILL[0]; a = torch.where(u == 3, 3, torch.where(u == 2, (w.fd + v) % 3, w.fd)) if f0 == 'lot' else w.fd if f0 == 'eats' else torch.full_like(w.fd, 3) if f0 == 'rests' else (w.fd + v) % 3")
one("w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); lg", "w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); hush = t >= 6 * COVERS and FILL[0] == 'quiet'; look, lamp, snd, felt = [z * 0 for z in (look, lamp, snd, felt)] if hush else (look, lamp, snd, felt); lg")
one("r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al)", "r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, w.savour.float(), al) * (0. if hush else 1.)")
one("tuple(x.clone() for x in st), OP)[0].reshape(n, 4).argmax(1)\n", "tuple(x.clone() for x in st), OP)[0].reshape(n, 4); lg_ = a; a = lg_.argmax(1)\n")
one("return float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2)))", "fp = (o == 0).float().argmax(1); ot = lg_[:, :3].masked_fill(torch.nn.functional.one_hot(fp, 3).bool(), -1e9).amax(1); rs = (lg_[:, 3] > ot).float(); return torch.tensor([float(.5 * (p(0, 1) - p(1, 1)) + .5 * (p(1, 2) - p(0, 2))), float(rs[cell == 0].mean() - rs[cell == 1].mean()), float((a == fp).float().mean())])")
exec(s_)
for x in ARG[2:]:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); th = flat(z) if isinstance(z, list) else E.load([x]); th = th[[int(q) for q in c[0].split(',')]] if c else th; th[:, E.OFF['bank.trust'][0]] = math.log(.3)
    for m in range(len(th)):
        q = E.named(th[m:m + 1]); name = '/'.join(x.split('/')[-2:]).replace('.pt', '')[-22:] + ' ' + (c[0].split(',')[m] if c else str(m))
        for f_ in ('lot', 'eats', 'rests', 'others', 'quiet'):
            FILL[0] = f_; P = [paid(q, k, True) for k in range(2)]; g_ = lambda *k: sum(p[k] for p in P) / 2
            print(f"{name:<24} {f_:<7}| " + ' ; '.join(f"{nm} {g_('failed', 8)[r]:.2f} | " + ' '.join(f"{j}: {g_('later', j)[r]:+.2f}" for j in GAPS) for r, nm in enumerate(('na', 'between', 'straight'))), flush=True)
