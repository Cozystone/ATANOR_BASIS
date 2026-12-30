"""ASKED (the lead, 10:03): from the second table on, at look ASK of every table, every life is asked at once: the mussel closes now, the belly is one half, nothing is in the hand (felt nought).  new: what she would do first (with the lamp she sees that it is closed) ; then her hand is led to it and slides off, and  slid: what she does at the look after that.  Counted where what feeds is in view (that hangs on the table, not on her).  Whatever her habit: 1/3.
seat maker, 12-30 10:15: does a brain find out how things open in this house (table_how.py), and keep it from one closing to the next, over TABLES tables in one uncut life?  exec it, then  r = how(brains, 'unseen', '굳') ; tell(names, r)
Hands beside it, all with true names (they know what feeds):  again | leave | other: a habit ;  finds: tries again, leave, other in turn, keeps what opened the last one (the ceiling of who carries the way along)"""
exec(compile(open('WORK/maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), globals()); import importlib, table_how; Td = importlib.reload(Td); table_how = importlib.reload(table_how)      # the bench keeps what it once read
G_MAX = 40
@torch.no_grad()
def how(p, bank='unseen', letter='굳', n=192, tables=6, seed=7, hand=None, ask=32, sched=None):
    M = len(p['where']) if hand is None else 1; N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); Rm = type('X', (I.WORLDS[letter],), dict(BANK=Td.bank(bank))); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17, device=DEV); ix = torch.arange(N, device=DEV); w = None; z = lambda *k, v=0, t=torch.long: torch.full((N, *k), v, dtype=t, device=DEV)
    FIRST, NEWS, nth, knows, eats, opens, stood = z(G_MAX, v=-1), z(G_MAX, v=-1), z(), z(t=torch.bool), torch.zeros(N, device=DEV), z(), z(); guess, tried, plan = z(), z(), z(); QN, QS, OPEN = z(tables, v=-1), z(tables, v=-1), torch.zeros(tables, 64, N, dtype=torch.bool, device=DEV)
    for v in range(tables):
        w0, w = w, Rm(N, g, True); w.floor, w.harm = .2, 1.
        if w0 is not None: w.store = w0.store.clone(); w.goes_on(w0)
        else: w.way = torch.arange(N, device=DEV) % 3; w.shut = torch.ones(N, dtype=torch.bool, device=DEV)      # every house begins closed
        if v == 0: nth = nth + 1
        if sched is not None: w.sched = sched[v]
        for t in range(64):
            asks, after = v > 0 and t == ask, v > 0 and t == ask + 1
            if asks: nth = nth + 1; knows = z(t=torch.bool); w.shut[:], w.cnt[:], w.age_[:], w.store[:], felt = True, 0, 0, .5, felt * 0
            w.sense(); look, near, al, shut = w.look.clone(), w.near.clone(), w.alive.clone(), w.shut.clone(); view = w.isfood.any(1); at = w.isfood.float().argmax(1); j = (nth - 1).clamp(0, G_MAX - 1)
            if hand is None: lg, _, _, st = J.beat(p, W(look), W(w.store), W(w.lamp), W(w.sound), W(felt), st, OP); a = lg.reshape(N, A).argmax(1)
            else:
                k = {'again': z(), 'leave': z() + 1, 'other': z() + 2}.get(hand, guess); oth = torch.where(w.there & ~w.isfood, torch.rand(N, 3, generator=g, device=DEV), torch.full((N, 3), -1., device=DEV)); a = torch.where(shut, torch.where(k == 0, torch.where(view, at, K), torch.where(k == 1, K, torch.where(oth.amax(1) >= 0, oth.argmax(1), K))), torch.where(view, at, K))
                if hand == 'finds': tried = torch.where(shut, tried + 1, 0); turn_ = tried > 6; guess = torch.where(turn_, (guess + 1) % 3, guess); tried = torch.where(turn_, 0, tried)
            did = torch.where((a < K) & w.isfood[ix, a.clamp(max=2)], 0, torch.where(a == K, 1, 2)); m = shut & view & knows & (FIRST[ix, j] < 0) & (nth <= G_MAX); FIRST[ix, j] = torch.where(m, did, FIRST[ix, j]); m2 = shut & view & (NEWS[ix, j] < 0) & (nth <= G_MAX); NEWS[ix, j] = torch.where(m2, did, NEWS[ix, j])
            if asks: QN[:, v] = torch.where(view, did, -1); a = torch.where(view, at, a); led = view
            if after: QS[:, v] = torch.where(view & led & w.slid & shut, did, -1)
            r, e, *_ = w.step(a); OPEN[v, t] = w.opened; sv = w.savour.float(); eats += (sv > 0) / (64 * tables); stood += shut; opens += w.opened; knows = (knows | w.slid) & w.shut & shut; nth = nth + w.closes; felt = J.felt_of(look, e, a, sv, al.float())
    way = w.way; out = []
    def rate(X, m):      # X, m: lives x closings (a mark, and whether there was anything to mark) -> a life's own mean, then the three ways weighed alike (a way that opens oftener has more closings: counted closing by closing a habit would look as if it knew)
        has = m.sum(1) > 0; r_ = (X & m).float().sum(1) / m.sum(1).clamp(min=1); return [float(r_[has & (W_ == l)].mean()) if (has & (W_ == l)).any() else float('nan') for l in range(3)]
    mean3 = lambda x: float(np.mean(x))
    for m in range(M):
        q = slice(m * n, m * n + n); F_, W_, P, nn = FIRST[q], way[q], NEWS[q], nth[q]; late = slice(4, 12); ok, has, ok2, has2 = F_ == W_[:, None], F_ >= 0, P == W_[:, None], P >= 0; one = lambda c: rate(F_[:, 1:20] == c, has[:, 1:20]); lv, ot, ag = one(1), one(2), one(0)
        A_N, A_S = QN[q], QS[q]; asked = lambda Y: (rate(Y == W_[:, None], Y >= 0), [mean3(rate(Y == c, Y >= 0)) for c in range(3)], .5 * (rate(Y == 1, Y >= 0)[1] - rate(Y == 1, Y >= 0)[2]) + .5 * (rate(Y == 2, Y >= 0)[2] - rate(Y == 2, Y >= 0)[1]))
        out.append(dict(new=asked(A_N), slid=asked(A_S), eats=float(eats[q].mean()), by=[float(eats[q][W_ == l].mean()) for l in range(3)], first=mean3(rate(ok[:, :1], has[:, :1])), late=mean3(rate(ok[:, late], has[:, late])), tells=.5 * (lv[1] - lv[2]) + .5 * (ot[2] - ot[1]), does=[mean3(ag), mean3(lv), mean3(ot)], closings=float(nn.float().mean()), opened=float(opens[q].float().mean()), shut=float(stood[q].float().mean()) / (64 * tables), news1=mean3(rate(ok2[:, :1], has2[:, :1])), news5=mean3(rate(ok2[:, late], has2[:, late])), n1=int(has[:, 0].sum()), n5=int((has[:, late].sum(1) > 0).sum())))
    how.opened = OPEN; return out
def ask_(nm, d): f3 = lambda x: ' '.join(f'{y:.2f}' for y in x); print(f"{nm:26s} ASKED at one look, all lives | a new closing: right {np.mean(d['new'][0]):.3f} (again leave other {f3(d['new'][0])}), does {f3(d['new'][1])}, TELLS {d['new'][2]:+.3f} | hand led to it and slid off: right {np.mean(d['slid'][0]):.3f} ({f3(d['slid'][0])}), does {f3(d['slid'][1])}, TELLS {d['slid'][2]:+.3f} | eats {d['eats']:.3f} ({f3(d['by'])}), closings {d['closings']:.1f}", flush=True)
def say(nm, d): print(f"{nm:30s} eats {d['eats']:.3f} (again {d['by'][0]:.2f} leave {d['by'][1]:.2f} other {d['by'][2]:.2f}) | first act after sliding off is the way of the house: 1st closing {d['first']:.2f} ({d['n1']}), 5th-12th {d['late']:.2f} ({d['n5']} lives) | TELLS {d['tells']:+.3f} | does again/nothing/another {d['does'][0]:.2f} {d['does'][1]:.2f} {d['does'][2]:.2f} | closings {d['closings']:.1f}, opened by the way {d['opened']:.1f}, stands closed {d['shut']:.2f}", flush=True)
