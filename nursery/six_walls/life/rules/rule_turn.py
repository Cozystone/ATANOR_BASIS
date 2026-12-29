"""How a home's child learns (home3.py, RULE=rule_turn): the rule chosen on 12-30 for the child, turn*5+grow, by the seat of memory (night/live/turned.py says why; used here as it is).  Seat life, 04:30.
Its own wholeness over the last minutes, as in the lead's fast9/learner.py; no dream, no old room.  Every push is seen along the axes on which the rooms of childhood push the brain it came with, divided by how hard they push there, and turned back.  Every good evening the day just lived is added to what is to be kept, in the same size.
What it keeps of childhood is measured once, when it first wakes with this rule (AX lives of 64 looks in each of the sixteen rooms, some ten seconds), and lies in a file of its own beside the life (LIFE.axes, some 30 MB, written then, every hour and every evening); the life itself, written every minute, stays as small as before.
AX, TIMES (how many times the rate: 5), GROW (0: the evenings add nothing)."""
import os, time, torch, learner, turned, anyroom as Y
E, DEV, OP, CHILD = learner.E, learner.DEV, learner.OP, learner.CHILD; AX, TIMES, GROW = int(os.environ.get('AX', 12)), float(os.environ.get('TIMES', 5)), os.environ.get('GROW', '1') == '1'
class Steps:      # what learner.py takes for its Adam: eight pushes from the same minutes, of which the first two count as news
    def __init__(s, T): s.T, s.k = T, 0
    def step(s, th, d, rate): s.T.step(th, d, TIMES * rate, count=s.k % 8 < 2); s.k += 1
class Learner(learner.Learner):
    def __init__(s, file, step, lam): super().__init__(file, step, 0.); s.T, s.file, s.stamp = None, None, 0
    def axes(s, file):      # called by the home once it knows where the life lies: take the axes from there, or measure them
        s.file = file
        if os.path.exists(file): z = torch.load(file, map_location=DEV, weights_only=False); s.T = turned.Turned.__new__(turned.Turned); vars(s.T).update(z['T']); s.stamp = z['stamp']; same = bool((z['birth'] == s.birth).all())
        else: same = False
        if not same: t = time.time(); s.T, s.stamp = turned.Turned(E, 16 * AX, s.rooms(), [0]), 0; s.write(); print(f'axes of childhood measured in {time.time() - t:.0f} s', flush=True)
        k = s.opt.k if isinstance(s.opt, Steps) else 0; s.opt = Steps(s.T); s.opt.k = k
    def write(s): torch.save(dict(T=vars(s.T), birth=s.birth, stamp=s.stamp), s.file + '.new'); os.replace(s.file + '.new', s.file)
    @torch.no_grad()
    def rooms(s):      # one(j): the push of the j-th of these lives in the rooms of childhood, the brain as it came (rooms_of in night/live/flock_life.py)
        X, a, LP, V, R, mk, _, hd, DT, FE, *FT = Y.lives(E.named(s.birth), [(k, AX) for k in CHILD], OP, 910001, act=True, floors=(.2,), T=64, rec=True)[1]; adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; Z = (X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hd, *s.rest(X, a, DT), *FT)
        return lambda j: E.push(s.birth, *[x.index_select(2, torch.tensor([j], device=DEV)) for x in Z][:11], s.opts, cnt=torch.full((1,), 64., device=DEV)).nan_to_num(0, 0, 0)
    small = lambda s: ('m', 'v', 'tm', 'w', 'A', 'D')
    def keep(s): return dict(th=s.th, older=s.older, birth=s.birth, n=s.n, days=s.days, on=s.on, base=s.base, k=s.opt.k, stamp=s.stamp, T={x: getattr(s.T, x) for x in s.small()}, buf=torch.cat(s.buf) if s.buf else None)
    def back(s, z):      # after the axes: what was gathered along other axes than these is left behind
        s.th.copy_(z['th']); s.older.copy_(z['older']); s.n, s.days, s.on, s.base, s.opt.k = z['n'], z['days'], z['on'], z['base'], z['k']; s.buf = list(z['buf'].split(1)) if z['buf'] is not None else []; s.p = E.named(s.th)
        if z['stamp'] == s.stamp: [setattr(s.T, x, z['T'][x]) for x in s.small()]
        else: s.T.w = 0.; [getattr(s.T, x).zero_() for x in ('m', 'v', 'tm')]
    def again(s): s.buf, s.on, s.T.w = [], True, 0.; [getattr(s.T, x).zero_() for x in ('m', 'v', 'tm')]
    def hour(s): s.write()
    def night(s, good):      # good: this evening's brain may stay, so its day is worth keeping; else the day is left out
        if good and GROW: s.T.evening(torch.ones(1, dtype=torch.bool))
        else: [x.zero_() for x in s.T.DL + s.T.DR]; s.T.nd = 0
        s.stamp += 1; s.write()
