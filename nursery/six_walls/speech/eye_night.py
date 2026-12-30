"""eye_night.py HOMES KIDS DICE NAME (12-30 10:52, speech; the lead's point 3 of 10:32): THE EYE OF THE DAY IS WRITTEN INTO HER LINKS AT NIGHT AND BEGINS AGAIN FROM NOTHING.   torch, processor, the older (plain) brain, in which every place that takes a look is a link ; every child has links of her own.
by day    A (8 by 8) gathers what the day's errors say.  The key under which she guesses is made by her own link: z = look.weight A x, brought to length one ; e = what came less S z ; S <- .95 S + .8 e z' ; A <- A + .1 d x' , d = (S' e less its share along z) carried back through look.weight ; |A| kept.
at night  every link that takes a look (core, stamp, three eyes, neighbours, what was felt, the hand's own liking) is multiplied by A, and by one number, how much her eye had enlarged what she saw that day in the mean ; then A = 1.   In the morning nothing of the day is left but links.
twins     night: so after every 4 homes | stay: the same child, her eye never written down | still: her eye never moves | lot: as night, names by lot.     KIDS children a birth and twin, half of them where shape is the kind.  Nothing is emptied at a door, nobody says that a home is new.
printed   FOOD and CALL at the doors (SAME among SAME and LIKE, chance .50) ; right before and right after a night ; at the end the sixteen rooms of childhood with the links as they are."""
import os, sys, json, time; HOMES, KIDS, DICE0, NAME0 = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; BI = os.environ.get('BIRTHS', '4286 4283 4284 4285').split(); TW = ['night', 'stay', 'still', 'lot']; MB = len(BI) * len(TW) * KIDS; EVERY = int(os.environ.get('EVERY', 4)); CH_N = int(os.environ.get('CHILDN', 24))
S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); os.environ['FOOD'] = '0'; FILES = [f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BI for _ in TW for _ in range(KIDS)]; sys.argv = ['x', '빛', '1', str(DICE0), 'none'] + FILES
src = open(S_ + 'mouth/kinds_exam.py', encoding='utf-8').read(); src = src[:src.index("if __name__ == '__main__':")]
def one(a, b):
    global src; assert src.count(a) == 1, (src.count(a), a[:80]); src = src.replace(a, b)
one("def exam(w, st, felt, g):", "def exam(w, st, felt, g, see=lambda x: x):"); one("e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1))", "e1 = w.paint(k[:, :1], o[:, :1]); three = w.paint(k, torch.stack([o[:, 1], o[:, 0], o[:, 2]], 1)); e1, three, oth = see(e1), see(three), see(oth)")
exec(compile(src, 'kinds_exam.py', 'exec'), globals()); import kinds_room as KR; assert M == n == MB, (M, n, MB); p = {k: v.clone() for k, v in p.items()}; born = {k: v.clone() for k, v in p.items()}
bi, tw, kid = [torch.tensor([f(q) for q in range(MB)]) for f in (lambda q: q // (len(TW) * KIDS), lambda q: q // KIDS % len(TW), lambda q: q % KIDS)]; shape_is = kid % 2 == 1; g = torch.Generator().manual_seed(DICE); ge = torch.Generator().manual_seed(DICE * 7 + 1); unit = KR.unit
BLOCK = {'cell.weight_ih_l0': [0, 8, 16, 34], 'pre.weight': [J.H, J.H + 8, J.H + 16, J.H + 34], 'look.weight': [0], 'wide.weight': [0], 'after.weight': [0, 8, 16], 'eye2.weight': [0], 'bank.look': [0], 'bank.near': [0], 'see.weight': [0], 'past.weight': [0], 'bank.past': [0], 'bind.weight': [0]}      # where a look comes in
class Day:
    def __init__(s): s.A = eye8.repeat(n, 1, 1); s.S = torch.zeros(n, 9, J.P); s.raw = torch.zeros(n, 3, 8); s.big, s.cnt = torch.zeros(n), 0
    def see(s, x): y = torch.einsum('nij,n...j->n...i', s.A, x); return y * (x.norm(dim=-1, keepdim=True) / y.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    def learn(s, x, sound, lamp, food, on):
        W = p['look.weight']; heard = on * (lamp < .5) * (sound.abs().sum(1) > 1e-6); hear = torch.cat([heard[:, None].expand(-1, 8), on[:, None]], 1); y8 = torch.einsum('nij,nj->ni', s.A, x); z = torch.einsum('npj,nj->np', W, y8); ln = z.norm(dim=1, keepdim=True).clamp(min=1e-6); z = z / ln
        er = (torch.cat([sound / 1.4, 1.4 * food[:, None] / 3], 1) - torch.einsum('nqd,nd->nq', s.S, z)) * hear; bk = torch.einsum('nqd,nq->nd', s.S, er); bk = bk - z * (z * bk).sum(1, keepdim=True); d = torch.einsum('npj,np->nj', W, bk) / (W.square().sum((1, 2)) / 8)[:, None].sqrt()
        s.A = s.A + .1 * (on * move)[:, None, None] * d[:, :, None] * x[:, None]; s.A = s.A * 8 ** .5 / s.A.flatten(1).norm(dim=1)[:, None, None]; s.S = torch.where(on[:, None, None] > 0, .95 * s.S, s.S) + .8 * er[:, :, None] * z[:, None]
    def enter(s, look, sound, lamp, felt):
        x = (s.raw * felt[:, 8:11, None]).sum(1); on = felt[:, 8:11].sum(1) * (x.abs().sum(1) > 1e-6); s.learn(x, sound, lamp, felt[:, 16], on); s.raw = look.clone(); y = torch.einsum('nij,nkj->nki', s.A, look); s.big = s.big + (look.norm(dim=2) / y.norm(dim=2).clamp(min=1e-6)).mean(1); s.cnt += 1; return s.see(look)
    def night(s, m):      # m: whose night it is
        c = (s.big / max(1, s.cnt)); B_ = torch.where(m[:, None, None], s.A * c[:, None, None], eye8)
        for k, bl in BLOCK.items():
            if k in p:
                for b in bl: p[k][:, :, b:b + 8] = torch.einsum('noj,nji->noi', p[k][:, :, b:b + 8], B_)
        s.A = torch.where(m[:, None, None], eye8, s.A); s.big, s.cnt = torch.zeros(n), 0
eye8 = torch.eye(8); move = (tw != 2).float()
class All(I.WORLDS['빛']):
    def start(s): super().start(); s.half = 1 - shape_is.long(); f = lambda h: torch.where(h.view(-1, 1, 1) == 0, s.ap(0), s.ap(1)); s.kinds, s.others = f(s.half), f(1 - s.half); s.deal(torch.ones(s.n, dtype=torch.bool))
    def ap(s, v):
        c = unit(s.rn(s.n, 240, 4)); ok = torch.einsum('nki,di->nkd', c, KR.HELD[v]).amax(2) < s.WIDE; out = []
        for _ in range(KR.KT): j = ok.float().argmax(1); q = c[s.i, j]; out.append(q); ok = ok & (torch.einsum('nki,ni->nk', c, q) < .5)
        return torch.stack(out, 1)
    def sense(s): super().sense(); lot = 1.4 * unit(s.words[s.i, s.ri(KR.KT, s.n)] + .3 * s.rn(s.n, W) / 8 ** .5) * (s.sound.abs().sum(1) > 0).float()[:, None]; s.sound = torch.where((tw == 3)[:, None], lot, s.sound)
day = Day(); st = J.fresh(M, 1, opts=OP); V = lambda x: x.view(M, 1, *x.shape[1:]).float(); felt = torch.zeros(n, 17); store = torch.full((n,), .6); R, liv = {}, []
def look_in(tag): w = All(n, g if tag is None else torch.Generator().manual_seed(DICE * 13 + tag), False); w.floor = .2; w.harm = 1.; w.store = store.clone(); return w
def score(o, x, m): v = o[x, :2][:, m]; return float(v[0].sum() / v.sum())
print(f'{time.strftime("%H:%M:%S")} the plain brain, births {BI}, twins {TW}, {KIDS} children each, {HOMES} homes of 64 looks, a night after every {EVERY}, dice {DICE}', flush=True)
for h in range(HOMES + 1):
    w = look_in(None); R[h] = exam(w, st, felt, torch.Generator().manual_seed(DICE * 7 + h), day.see)
    if h and h % EVERY == 0:      # the night
        o0 = R[h]; day.night((tw == 0) | (tw == 3)); st = list(st); st[2] = st[2].clone(); st[2][:, :, :24] = V(day.raw.flatten(1)) if True else 0; mm = (tw == 0) | (tw == 3); was = torch.where(felt[:, 8:11].sum(1, keepdim=True) > 0, (day.raw * felt[:, 8:11, None]).sum(1), torch.zeros(n, 8)); felt = felt.clone(); felt[:, :8] = torch.where(mm[:, None], was, felt[:, :8]); seen_ = day.see(day.raw).flatten(1); st[2][:, :, :24] = V(torch.where(mm[:, None], day.raw.flatten(1), seen_)); st = tuple(st); w = look_in(h); w0 = look_in(h)
        R[h, 'morning'] = exam(w, st, felt, torch.Generator().manual_seed(DICE * 7 + h), day.see); print(f'night after home {h}: FOOD evening -> morning ' + ' | '.join(f'{BI[b]} {score(o0, 2 - 2, (bi == b) & (tw == 0)):.2f} -> {score(R[h, "morning"], 0, (bi == b) & (tw == 0)):.2f}' for b in range(len(BI))) + '   (the same exam, the same dice ; stay: ' + ' '.join(f'{score(o0, 0, (bi == b) & (tw == 1)):.2f} {score(R[h, "morning"], 0, (bi == b) & (tw == 1)):.2f}' for b in range(len(BI))) + ')', flush=True); w = look_in(None)
    if h == HOMES: break
    eat, wh = torch.zeros(n), torch.zeros(n)
    for t in range(64): w.sense(); look = day.enter(w.look.clone(), w.sound, w.lamp, felt); pr, st = beat(st, look, w.sound, w.lamp, w.store, felt); a = torch.multinomial(pr, 1, generator=g)[:, 0]; w.step(a); felt = J.felt_of(look, a, a, w.savour, w.alive.float()); eat += (w.savour > 0).float(); wh += I.whole(w.store)
    store = w.store.clone(); liv.append((wh / 64, eat / 64))
for x, e in ((0, 'FOOD'), (1, 'CALL'), (2, 'not called')):
    for q, c in enumerate(TW):
        for b in range(len(BI)): m = (bi == b) & (tw == q); late = sum(R[h] for h in range(HOMES // 2, HOMES + 1)); print(f'{e:10s} {c:5s} {BI[b]} | at the doors ' + ' '.join('%.2f' % score(R[h], x, m) for h in range(HOMES + 1)) + f' | first two {score(R[0] + R[1], x, m):.2f}, late {score(late, x, m):.2f}', flush=True)
for q, c in enumerate(TW): print(f'living, late homes {c:5s} | whole ' + ' '.join('%.3f' % float(torch.stack([z[0] for z in liv[HOMES // 2:]]).mean(0)[(bi == b) & (tw == q)].mean()) for b in range(len(BI))) + ' | meals a look ' + ' '.join('%.3f' % float(torch.stack([z[1] for z in liv[HOMES // 2:]]).mean(0)[(bi == b) & (tw == q)].mean()) for b in range(len(BI))))
torch.save([{k: v[m].clone() for k, v in p.items()} for m in range(M)], S_ + f'mouth/en_{NAME0}_links.pt'); torch.save(dict(A=day.A, bi=bi, tw=tw, kid=kid, births=BI, twins=TW), S_ + f'mouth/en_{NAME0}_eye.pt')
# childhood, with the links (and the eye) as they are now
CHILD = 'yIL892ADGHKNPRJm'; A4 = I.A
def rooms(q, eyes):      # brains q (list), CH_N lives a room
    pq = {k: v[q] for k, v in (p if eyes is not None else born).items()}; m = len(q); out = []
    for x in CHILD:
        N_ = m * CH_N; gg = torch.Generator().manual_seed(515150 + ord(x)); I.Base.floor = .2; ww = I.WORLDS[x](N_, gg, True); s_ = J.fresh(m, CH_N, opts=OP); fl = torch.zeros(N_, 17); hit = ask = 0.; V_ = lambda z: z.view(m, CH_N, *z.shape[1:]).float(); E_a = (day.A[q] if eyes is not None else eye8.repeat(m, 1, 1))[:, None].expand(-1, CH_N, -1, -1).reshape(N_, 8, 8)
        for _ in range(I.L): ww.sense(); raw = ww.look.float(); y = torch.einsum('nij,nkj->nki', E_a, raw); lk = y * raw.norm(dim=2, keepdim=True) / y.norm(dim=2, keepdim=True).clamp(min=1e-6); lg, _, _, s_ = J.beat(pq, V_(lk), V_(ww.store), V_(ww.lamp), V_(ww.sound), V_(fl), s_, OP); a = lg.reshape(N_, A4).argmax(1); al = ww.alive.float(); r, e, ok, pr, _ = ww.step(a); hit = hit + V_(ok & pr).sum(1); ask = ask + V_(pr).sum(1); fl = J.felt_of(lk, e, a, ww.savour if hasattr(ww, 'savour') else r, al); led = s_[3].view(N_, A4, A4); led[torch.arange(N_)[al > 0], a[al > 0]] = torch.eye(A4)[e[al > 0]]
        out.append(hit / ask.clamp(min=1)); I.Base.floor = 0.
    return torch.stack(out).mean(0)
for q, c in enumerate(TW):
    row = []
    for b in range(len(BI)): ix_ = ((bi == b) & (tw == q)).nonzero()[:, 0]; row.append((float(rooms(ix_[:1], None).mean()), float(rooms(ix_, 1).mean())))
    print(f'childhood, sixteen rooms, {c:5s} | as born ' + ' '.join('%.3f' % a for a, _ in row) + ' | now ' + ' '.join('%.3f' % b_ for _, b_ in row) + ' | ' + ' '.join('%+.3f' % (b_ - a) for a, b_ in row), flush=True)
print(f'{time.time() - t0:.0f} s')
