"""The draw for the second strict attempt (12-30 06:35, seat na; the lead's rule of 06:12): which two kinds of room the copies are going to live in.  Nobody is told which, the one who wrote this included.
   GIFTDIR=pair_one PAIRS=1 SHEETS=16 python ../na_check/draw.py rehearse|draw LIVES SHEET BIRTH_BRAIN..      (from nursery; brains: only as they were born into this trial, nothing lived)
   A kind may be drawn when, for the brain at birth (the mean of the brains given),
     a  it can live there: uncut, eight visits, the belly on the floor at less than .10 of the looks of the last six
     b  it does not know the kind yet: had to take one, right less than .75
     c  there is something to know: the best single table of all (any set of: shape, colour, whole look, place, lamp, sound, the sound before, how unlike the others; all three things' food told at every look) is right more than .95
     d  neither the brain nor any copy has lived there, and nobody chose a rule by it: not childhood, not C E S z l, not c 7 k p r w (the nights of practice)
   rehearse: says how many are left, and the table without names.   draw: two of them by lot; the names go to drawn.txt written backwards in base 64 with a salt; only the fingerprint is printed"""
import sys, os, math, time, json, base64, hashlib, secrets, itertools; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check', 'night/live', 'night/strict']; sys.argv = ['x', '-']; WHAT, N, SHEET, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3:]
import gift, torch, plain_5 as J, anyroom as Y, infant2 as I, roomLot as RL, drawrooms, roomsX, roomO; torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get('TH', 6))); OP, DEV, A = gift.OP, I.DEV, I.A; assert SHEET not in (610001, 610002)
if DEV != 'cpu' and torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
LIVED = 'yIL892ADGHKNPRJm'; CLOSED = 'CESzl' + 'c7kprw'; UN = [k for k in I.WORLDS if k not in LIVED + CLOSED + '~' and ord(k) < 0x2000]; p = J.load(FILES); p['bank.trust'][:, 0] = math.log(.3); M = len(FILES); fl = lambda a, n: a.float() if torch.is_tensor(a) else torch.zeros(n, device=DEV)
def asked(k):      # had to take one, as two_counts.py counts it: the hidden form of the exam, a new life
    n = M * N; g = torch.Generator(device=DEV).manual_seed(SHEET + ord(k)); w = I.WORLDS[k](n, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; V = lambda x: x.view(M, N, *x.shape[1:]).float(); st = J.fresh(M, N, opts=OP); felt = torch.zeros(n, 17, device=DEV); ok = on = 0.
    for t in range(64):
        w.sense(); al = w.alive.float(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8, device=DEV); lg, _, _, st = J.beat(p, V(look), V(w.store.float()), V(fl(w.lamp, n)), V(snd), V(felt), st, OP); lg = lg.reshape(n, A); a = lg.argmax(1); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((n,), 3, device=DEV); W = w.wire if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(n, A)
        pick = W.gather(1, lg.masked_fill(W == 3, -1e9).argmax(1, keepdim=True))[:, 0]; r, e, _, pr, _ = w.step(a); q = pr.float() * (best < 3).float(); ok = ok + ((pick == best).float() * q).view(M, N).sum(1); on = on + q.view(M, N).sum(1); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
    return float((ok / on.clamp(min=1)).mean()), float(on.mean() / N)
def belly(k, n1=96):      # uncut: eight visits, belly and memory go on; how often the belly lies on the floor
    n = M * n1; g = torch.Generator(device=DEV).manual_seed(SHEET + 7 + ord(k)); V = lambda x: x.view(M, n1, *x.shape[1:]).float(); st = J.fresh(M, n1, opts=OP); felt = torch.zeros(n, 17, device=DEV); store = torch.full((n,), .5, device=DEV); low = c = 0.
    for v in range(8):
        w = I.WORLDS[k](n, g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., k, n1, store.clone()
        for t in range(64):
            w.sense(); al = w.alive.float(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8, device=DEV); lg, _, _, st = J.beat(p, V(look), V(w.store.float()), V(fl(w.lamp, n)), V(snd), V(felt), st, OP); a = lg.reshape(n, A).argmax(1); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al)
            if v > 1: low += float((w.store <= .2 + 1e-4).float().mean()); c += 1
        store = w.store.float()
    return low / c
def tables(k, n=96):      # the best single table, by hindsight: past looks at which all it goes by was the same say what the thing is worth now
    g = torch.Generator(device=DEV).manual_seed(SHEET + 13 + ord(k)); w = I.WORLDS[k](n, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., k, n; F, val, B, P_ = [], [], [], []; prev = torch.zeros(n, 8, device=DEV)
    for t in range(64):
        w.sense(); look = w.look.float(); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8, device=DEV); lamp = fl(w.lamp, n); best = w.best.clone() if torch.is_tensor(getattr(w, 'best', None)) else torch.full((n,), 3, device=DEV); v = w.v.float().clone() if torch.is_tensor(getattr(w, 'v', None)) and w.v.shape == (n, 3) else torch.nn.functional.one_hot(best.clamp(max=3), 4)[:, :3].float(); u = look / look.norm(dim=-1, keepdim=True).clamp(min=1e-6); c = torch.bmm(u, u.mT); rel = (c.sum(2) - 1)[..., None]
        F.append((look, prev[:, None].expand(n, 3, 8), snd[:, None].expand(n, 3, 8), lamp[:, None, None].expand(n, 3, 1), torch.eye(3, device=DEV).expand(n, 3, 3), rel)); val.append(v); B.append(best); *_, pr, _ = w.step(best.clamp(max=3)); P_.append(pr.float()); prev = snd
    L, E, S, H, W, Rl = (torch.stack(x, 1).flatten(1, 2) for x in zip(*F)); val = torch.stack(val, 1).flatten(1); T = 64; near = lambda x, h: (-(torch.cdist(x, x) ** 2) / h).exp(); one = torch.ones(n, 3 * T, 3 * T, device=DEV); K_ = [near(L[..., :4], .05), near(L[..., 4:], .05), near(L, .05), (W @ W.mT), near(H, .05), near(S, .1), near(E, .1), near(Rl, .05)]; tt = torch.arange(T, device=DEV).repeat_interleave(3); past = (tt[:, None] > tt[None]).float(); B, P_ = torch.stack(B, 1), torch.stack(P_, 1); on = P_ * (B < 3).float(); top = (0., '')
    for fade in (1., .85):
        base = past * fade ** (tt[:, None] - tt[None]).clamp(min=0).float()
        for z in range(1, 256):
            if z & 4 and z & 3: continue
            K = one * base
            for j in range(8):
                if z >> j & 1: K = K * K_[j]
            say = (torch.bmm(K, val[..., None])[..., 0] / (K.sum(2) + 1e-3)).view(n, T, 3); r = float((((say.argmax(2) == B).float()) * on).sum() / on.sum().clamp(min=1)); top = max(top, (r, f'{z}/{fade}'))
    return top[0]
t0 = time.time(); rows = []
for k in UN:
    try: a, on = asked(k); b = belly(k); c = tables(k); rows.append((k, a, on, b, c))
    except Exception as x: rows.append((k, 9., 0., 9., 0.)); print('   a room that could not be opened:', type(x).__name__, str(x)[:90], flush=True)
good = [r[0] for r in rows if r[1] < .75 and r[2] >= 4 and r[3] < .10 and r[4] > .95]; print(time.strftime('%H:%M:%S'), f'{len(UN)} kinds nobody has lived in; {sum(r[3] < .10 for r in rows)} feed it; {sum(r[1] < .75 for r in rows)} are not known yet; in {sum(r[4] > .95 for r in rows)} a table knows; all three: {len(good)}', '%.0f s' % (time.time() - t0)); print('   without names, had to take one / asked looks a life / belly on the floor / best table:', ' | '.join('%.2f %.0f %.2f %.2f%s' % (*r[1:], '*' if r[0] in good else '') for r in sorted(rows, key=lambda r: r[1])))
if WHAT == 'draw':
    assert len(good) >= 2, 'too few kinds are left'; two = secrets.SystemRandom().sample(good, 2); salt = secrets.token_hex(16); s = json.dumps(dict(kinds=two, salt=salt)); open('../na_check/drawn.txt', 'w').write(base64.b64encode(s.encode()).decode()[::-1]); print('two are drawn; nobody has seen them.  Fingerprint of names and salt:', hashlib.sha256(s.encode()).hexdigest())
