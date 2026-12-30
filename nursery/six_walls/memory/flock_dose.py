"""flock_dose.py TAG UPDATES DICE FILES     (seat 기억, 12-30 11:15)   later_dose.py made quick: every copy lives its own kinds, all copies in one beat ; what she did the first time is not gone through again to know it.   Hundreds of lives at once: a ruler, not a way to bring anybody up.
ARMS='KINDS/0/2e-5/turn*10+news[+later[*share]|+truth]', LIVES a copy at every update, its KINDS in equal numbers, half of them never let the belly under .2.
   (none)   what came of it (the lesson as it is: one touch a look, good or not, some ten looks ahead)
   +later   her own LATER SELF: at the end of the visit she goes through it once more, with all in mind that the first time left her ; what she would do now is what she should have done then ; where she touched, how it tasted.  *share: that much of the push, the rest the lesson as it is
   +truth   somebody who sees which thing is the good one (the ceiling ; never to be used on a child)
   How often she rests is not taught by either: only WHICH thing.
SCHED='㊄:320,k:320x2,㊄:80+k:240,k:320x3;..'  (one a copy, instead of the KINDS in equal numbers) what is lived at every update, xN: N updates so ; for the curve of forgetting
READK='㊄,㊄,w,..' (one a copy) with READ_AT='1,2,..': there every copy is asked its kind (had she to pick, looks 33-64 or the asked ones, from an empty mind, 515181, READN lives), as she lives and while she feels hungry: printed at once, birth first
Links kept at KEEP updates.  EVES='3,4,..': after these updates the guard of a copy with +grow takes in what was lived since the last time."""
import sys, os, time; KEPT_AT = {int(x) for x in os.environ.get('KEEP', '').split(',') if x}; SRC = open('night/live/join_life2.py', encoding='utf-8').read(); assert SRC.count("set('CESzc7") == 1; SRC = SRC.replace("set('CESzc7", "set('CESc7"); cut = SRC.index('SAID = dict('); __doc__ = None
exec(compile(SRC[:cut], 'night/live/join_life2.py', 'exec'), globals())
from same_lives import same      # copies that live the same kind in equal numbers live the same lives (their own hands, their own ends): what differs between them is the lesson
def rooms_here():      # the rooms a second time, on the processor (11:33: on a crowded card every small question of a room waits its turn ; a look took a third of a second): the same files, brought in once more while the card is hidden
    names = [k for k in sys.modules if k.startswith('room') or k in ('nursery', 'infant2', 'home_room') or k in os.environ.get('ROOMFILES', '').split(',') or k in {getattr(x, '__module__', '') for x in I.WORLDS.values()}]; old = {k: sys.modules.pop(k) for k in names}; was = torch.cuda.is_available; torch.cuda.is_available = lambda: False
    try: import infant2 as I2; [__import__(k) for k in names if k not in ('nursery', 'infant2')]
    finally: torch.cuda.is_available = was; sys.modules.update(old)
    assert str(I2.DEV) == 'cpu' and set(I2.WORLDS) >= KINDS_ALL, sorted(KINDS_ALL - set(I2.WORLDS)); return I2
UPS, LIVES, PARTS_ = PARTS, int(os.environ.get('LIVES', 320)), int(os.environ.get('PUSHES', 4)); s2 = lambda x: x.sum((1, 2), keepdim=True); SAY = {}
SHARE = torch.tensor([1. if '+truth' in r else float((re.search(r'[+]later(?:[*]([0-9.]+))?', r) or [0, 0])[1] or ('+later' in r)) for r in RULE], device=DEV); TRUE_ = torch.tensor(['+truth' in r for r in RULE], device=DEV); TOLD = (SHARE > 0).nonzero()[:, 0]; OWN = (SHARE < 1).nonzero()[:, 0]; HERS = ((SHARE > 0) & ~TRUE_).nonzero()[:, 0]
def days(x):      # '㊄:320,k:320x2,㊄:80+k:240' -> one list of (kind, lives) an update
    out = []
    for d_ in x.split(','):
        d_, *rep = d_.split('x') if 'x' in d_ else (d_,); q_ = [(y.split(':')[0], int(y.split(':')[1])) for y in d_.split('+')]; assert sum(c for _, c in q_) == LIVES and all(k in KINDS_ALL for k, _ in q_), d_; out += [q_] * (int(rep[0]) if rep else 1)
    return out
KINDS_ALL = set(''.join(KINDS)); SCHED = [days(x) for x in os.environ['SCHED'].split(';')] if os.environ.get('SCHED') else None; assert SCHED is None or len(SCHED) == M and all(len(x) == UPS for x in SCHED), [len(x) for x in SCHED or []]; plan_ = lambda u: [x[u - 1] for x in SCHED] if SCHED else [[(k, LIVES // len(ks)) for k in ks] for ks in KINDS]
I2 = rooms_here(); torch.set_num_threads(int(os.environ.get('TH', 3))); wire_ = lambda w: w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A).expand(w.n, A)      # which thing an act leads to (the stairs have no hand of their own: act = place)
@torch.no_grad()
def apart(p, plans, seed):      # anyroom.lives, but every copy lives its own kinds ; a room of one kind holds the lives of all copies that live there
    m_, n = len(plans), sum(c for _, c in plans[0]); assert all(sum(c for _, c in q) == n for q in plans); N = m_ * n; g_, gw = torch.Generator(device=DEV).manual_seed(seed), torch.Generator().manual_seed(seed); of = {}
    for m, q in enumerate(plans):
        at = 0
        for k, c in q:
            for j, fl in enumerate((0., .2)): c_ = c * (j + 1) // 2 - c * j // 2; of.setdefault((k, fl), []).append(torch.arange(m * n + at, m * n + at + c_)); at += c_
    ws, rows, tw = [], [], []
    for (k, fl), r in of.items():
        m2 = len(r) if len({len(x) for x in r}) == 1 else 1; r = torch.cat(r); tw.append((m2, len(r) // m2))
        with same(*tw[-1]): w = I2.WORLDS[k](len(r), gw, False)
        w.floor = fl; w.harm = 1.; w.room = k; w.wide = len(r); ws.append(w); rows.append(r)
    order = torch.cat(rows); back = order.argsort(); cut_ = [len(r) for r in rows]; i = torch.arange(N, device=DEV); V = lambda x: x.view(m_, n, *x.shape[1:]).float(); st, felt = J.fresh(m_, n, opts=OP), torch.zeros(N, 17, device=DEV); Z, P4, WO, FT = [[] for _ in range(7)], [], [], []
    for t in range(64):
        for w, q in zip(ws, tw):
            with same(*q): w.sense()
            w.lived = w.alive
        c = lambda k, z=(): torch.cat([getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(w.n, *z) for w in ws])[back]; now = torch.cat([c('look').flatten(1), c('sound', (8,)), c('store')[:, None], c('lamp')[:, None], c('alive')[:, None]], 1).to(DEV); look, sound, store, lamp, al = now[:, :24].view(N, 3, 8), now[:, 24:32], now[:, 32], now[:, 33], now[:, 34]; lg, v, _, st = J.beat(p, V(look), V(store), V(lamp), V(sound), V(felt), st, OP); FT.append(J.trusted(st).float()); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g_)[:, 0]; X = torch.cat([look.flatten(1), sound, store[:, None], lamp[:, None], felt], 1)
        went = []; ah = a.cpu()[order]
        for w, x, q in zip(ws, ah.split(cut_), tw):
            with same(*q): went.append(w.step(x))
        r, e, ok, pr, _ = [torch.cat(x)[back] for x in zip(*went)]; came = torch.cat([r.float()[:, None], e.float()[:, None], (c('savour') if OP & J.TASTE else r.float())[:, None], torch.cat([torch.cat([w.v.float(), torch.zeros(w.n, 1)], 1).gather(1, wire_(w)) for w in ws])[back]], 1).to(DEV); r, e, sense = came[:, 0], came[:, 1].long(), came[:, 2]; P4.append(lp.exp().view(m_, n, A)); WO.append(came[:, 3:].view(m_, n, A))
        for z, x in zip(Z, (X, a.to(torch.uint8), lp[i, a], v.reshape(N), r, (al > 0).to(torch.uint8), sense)): z.append(x)
        felt = J.felt_of(look, e, a, sense, al)
    X, a, LP, VAL, RW, mk, FE = (torch.stack([x.view(m_, n, *x.shape[1:]) for x in z], 1).contiguous() for z in Z); return X, a, LP, VAL, RW, mk, FE, torch.stack(P4, 1), torch.stack(WO, 1), st, torch.stack(FT, 1).contiguous()
@torch.no_grad()
def batch(u):
    X, a, LP, V, R, mk, FE, first, WO, st, FT = apart(E.named(th), plan_(u), DICE * 100000 + u); DT = torch.ones_like(R); hd = torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); on = (mk & 1).float(); ret = (adv + V).contiguous(); mu = s2(adv * on) / s2(on); sd = (s2((adv - mu) ** 2 * on) / s2(on)).sqrt(); lesson = ((adv - mu) / (torch.maximum(sd, S0) + 1e-6)).contiguous(); right = ((WO > 0) & (WO == WO.amax(3, keepdim=True))).float(); hers = lesson.clone()
    if len(TOLD):
        say = right.clone()
        if len(HERS):      # once more through the same looks with the mind the first time left her
            p, s_, L_ = E.named(th[HERS]), tuple(x[HERS] for x in st), []
            for t in range(64): x = X[HERS, t]; lg, _, _, s_ = J.beat(p, x[..., :24].reshape(len(HERS), -1, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], s_, OP); L_.append(lg.reshape(len(HERS), -1, A).softmax(2))
            v = torch.stack(L_, 1); went = torch.cat([X[HERS, 1:, :, 42:45].sum(3) > .5, FE[HERS, -1:] != 0], 1)[..., None]; one = torch.nn.functional.one_hot(a[HERS].long(), A).float(); L0 = p['hand.prior'].view(-1, 1, A, A); led = (L0.softmax(3) if OP & 8 else L0) + s_[-1]; still = torch.nn.functional.one_hot(led[..., 3].argmax(2), A).float() * (led[..., 3].amax(2, keepdim=True) > .5); w = torch.where(went & (FE[HERS][..., None] > 0), one, torch.where(went & (FE[HERS][..., None] < 0), v * (1 - one), v)) * (1 - still[:, None]); f_ = first[HERS]; full = w.sum(3, keepdim=True); say[HERS] = torch.where(full > 1e-4, w / full.clamp(min=1e-6) * (1 - (f_ * still[:, None]).sum(3, keepdim=True)) + f_ * still[:, None], f_)
        if bool(TRUE_.any()): q = right[TRUE_]; f_ = first[TRUE_]; stay = torch.nn.functional.one_hot(torch.full((1,), 3, device=DEV), A).float(); assert bool((q[..., 3] == 0).all()); say[TRUE_] = torch.where(q.sum(3, keepdim=True) > .5, q / q.sum(3, keepdim=True).clamp(min=1) * (1 - f_[..., 3:]) + f_ * stay, f_)      # (only for rooms whose act is their place: the stairs)
        q3 = (say[..., :3] * 1023).round().long(); hers = (q3[..., 0] | q3[..., 1] << 10 | q3[..., 2] << 20).to(torch.int32).view(torch.float32).contiguous(); one3 = lambda z: z[..., :3] / z[..., :3].sum(3, keepdim=True).clamp(min=1e-6); ok = on * (right[..., :3].sum(3) > 0).float(); tr = lambda z: ((one3(z) * right[..., :3]).sum(3) * ok).sum((1, 2)) / ok.sum((1, 2)).clamp(min=1); SAY.update(said=tr(say), did=tr(first))
    return (X, a, LP, lesson, ret, FE, mk, hd, last, EL, EW, FT), hers
@torch.no_grad()
def ask(p, say):      # every copy its own kind ; chance is out of it, she takes what she would take had she to take one
    global BORN_; n = int(os.environ.get('READN', 400)); out = []
    for hold in (None, .3):
        res, at = torch.zeros(M), {}; [at.setdefault(k, []).append(m) for m, k in enumerate(READK)]
        for k, ms in at.items():
            q = {x: v[ms] for x, v in p.items()}; m_ = len(ms); g_ = torch.Generator().manual_seed(515181 + ord(k))
            with same(m_, n): w = I2.WORLDS[k](m_ * n, g_, True)
            w.floor, w.harm, w.room, w.wide = .2, 1., k, n; V = lambda x: x.view(m_, n, *x.shape[1:]).float(); st, felt = J.fresh(m_, n, opts=OP), torch.zeros(m_ * n, 17, device=DEV); f_ = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(m_ * n); hit = due = 0.
            for t in range(64):
              with same(m_, n):
                w.sense(); w.lived = w.alive; now = torch.cat([w.look.float().flatten(1), w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(m_ * n, 8), w.store.float()[:, None], f_(w.lamp)[:, None], w.alive.float()[:, None]], 1).to(DEV); look, snd, store, lamp, al = now[:, :24].view(-1, 3, 8), now[:, 24:32], now[:, 32], now[:, 33], now[:, 34]; lg, _, _, st = J.beat(q, V(look), V(store if hold is None else torch.full_like(store, hold)), V(lamp), V(snd), V(felt), st, OP); lg = lg.reshape(m_ * n, A); a = lg.argmax(1); lh = lg.float().cpu(); ah = a.cpu(); W_ = wire_(w); best = w.best.clone(); pick = W_.gather(1, lh.masked_fill(W_ == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, ok, pr, _ = w.step(ah); on = pr.float() * (best < 3).float(); hit = hit + V((pick == best).float() * on).sum(1); due = due + V(on).sum(1); felt = J.felt_of(look, e.to(DEV), a, (w.savour if hasattr(w, 'savour') else r).float().to(DEV), al)
            res[torch.tensor(ms)] = (hit / due.clamp(min=1))
        out.append(res)
    BORN_ = out if BORN_ is None else BORN_; print(f'{time.strftime("%H:%M")} {say} | knows (as she lives / hungry), over birth: ' + ' ; '.join(f'{m} {READK[m]} {out[0][m]:.3f} ({out[0][m] - BORN_[0][m]:+.3f}) / {out[1][m]:.3f} ({out[1][m] - BORN_[1][m]:+.3f})' for m in range(M)), flush=True)
BORN_, READK, READ_AT = None, [x for x in os.environ.get('READK', '').split(',') if x], {int(x) for x in os.environ.get('READ_AT', '').split(',') if x}; assert not READK or len(READK) == M
def keep(u): torch.save([{k: v[m].cpu().clone() for k, v in E.named(th).items()} for m in range(M)], f'{W}/d{u}.pt')
if TURN: TURN.keep = .9
EVES = {int(x) for x in os.environ.get('EVES', '').split(',') if x}
start = th.clone(); print(time.strftime('%H:%M'), 'START', ARG, ARMS, 'lives', LIVES, 'kept at', sorted(KEPT_AT), 'share told by another than what came of it', f(SHARE), flush=True); READK and ask(E.named(th), 'birth')
for u in range(1, UPS + 1):
    t0 = time.time(); Z, hers = batch(u); t1 = time.time()
    for e_ in range(EP):
        for q_ in torch.randperm(LIVES, generator=g, device=DEV).chunk(PARTS_):
            z = [x.index_select(2, q_).contiguous() for x in Z]; h_ = hers.index_select(2, q_).contiguous(); d = torch.zeros_like(th); cnt = (z[6] & 1).sum((1, 2)).float()
            for i_, w_, u_ in (OWN, {}, 1 - SHARE), (TOLD, dict(clip=-1.), SHARE):
                if len(i_): d[i_] += u_[i_, None] * push(th[i_], [(h_ if w_ and j_ == 3 else x)[i_].contiguous() for j_, x in enumerate(z)], opts[i_], cnt=cnt[i_], **w_)
            if TURN: TURN.step(th, d, turn_ * LR, count=e_ == 0, floor=V0)
            opt.step(th, d, LRA)
    if TURN and u in EVES and bool(grow.any()): TURN.evening(grow, rooms=LIVES / PARTS_)      # +grow: at the end of these days what was lived is added to what is kept, as in a life (a push here is the mean of LIVES / PUSHES rooms, there of some four)
    if u in KEPT_AT: keep(u)
    if u in KEPT_AT or u in (1, 2) or u % 5 == 0: print(f'{time.strftime("%H:%M")} update {u:3d} | way {f((th - start).norm(dim=1).cpu())} | thrown away {int(opt.bad.sum())}' + (f' | of what is said is true {f(SAY["said"])}, of what she would do {f(SAY["did"])}' if SAY else '') + f' | lived {t1 - t0:.1f} s, learnt {time.time() - t1:.1f} s', flush=True)
    if u in READ_AT: ask(E.named(th), f'after {u}')
print('END', TAG, time.strftime('%H:%M'))
