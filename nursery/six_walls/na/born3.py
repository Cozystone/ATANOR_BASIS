# seat na, 12-30, second wall: many ways of listening and of being born side by side, nothing learnt.  Every copy its own recipe, words joined by '/':   n=48/few=2/d=7/fam=2 ...
#   n newborn sheets (16 grown ones stay)   few ears each opens, by lot from the digits   g loudness of the look wires   h how hard ears open or shut   d dice   feet=1: ears drawn WITH return, a second foot on the look is a second set of wires, multiplied (a cell may stand twice on one sense)
#   ears=013 the very ears for every newborn sheet (0 look 1 place 2 lamp 3 sound 4 past 5 echo; 00 the look twice)   echo=1: feet may land on a sixth place too, the sound of the look before
#   old=1 the old trust alone   share=x the old reckoning added to the new   s sharpness   call=old / rest=old  the old trust only when the lamp is on / off   two=1 a reckoning of its own for lamp on and lamp off   group=x the old self stays whole: the sixteen, listened to by the old trust, count as one sheet with a head start of x (log) over all newborn together; a newborn sheet is heard only if it foretells food better than the whole old self   loud=x the answer of the bank read so many times louder   fam=x a sheet is heard the more the better it knows this very scene (a row that learns to answer 'yes, I have been here')
# GBX=(16 + most) python born3.py N SHEET ROOMS RECIPE,RECIPE.. BRAIN[,BRAIN..]     ROOMS: pairs SP, three SPN, child, unseen, or room:X for the letter X
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; GBX = int(os.environ.get('GBX', 16)); os.environ.setdefault('CPU', '1')
import gift, plain_5 as P0, infant2 as I, types, torch, roomLot as RL; torch.set_num_threads(int(os.environ.get('TH', 6))); CB = 12
def wide(m):
    t = open(gift.G / 'plain_5.py', encoding='utf-8').read(); m.__file__ = P0.__file__
    def r(a, b, k=1): nonlocal t; assert t.count(a) == k, (a[:80], t.count(a)); t = t.replace(a, b)
    r('BANK, GB, CB, PB, LAMB = 268435456, 16, 12, 192, .98', f'BANK, GB, CB, PB, LAMB = 268435456, {GBX}, 12, {GBX * 12}, {os.environ.get("FADE", ".98")}')
    r("Fe_ if food_ else Fe_; tr_ = " if False else "if food_ else Fe_; tr_ = (-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2);", "if food_ else Fe_; tr_, Xs_ = LISTEN(p, st, Fe0_, Fe_, Lr, lampw, lampl, did, one_, Pd_, felt, pb, lw_, lk_, ex); Xs_ = torch.cat([Xs_, tonew], 2);")
    r("Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:].view(M, n, GB, A))", "Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:(2 + A) * GB].view(M, n, GB, A))")
    r("one_ = torch.ones_like(store) if not timed else el;", "Fe0_ = Fe_; one_ = torch.ones_like(store) if not timed else el;")
    r("qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5);", "ask_ = torch.stack(askb, 2); fam_ = torch.einsum('mngc,mnkgc->mnkg', Xs_[..., 2 * GB:-W].view(M, n, GB, CB), ask_); tr_ = GROUP(p, (tr_[:, :, None] + p['v.fam'][:, None, None, None] * fam_), OLDW[0]); SPY.append(tr_) if SPY is not None else None; qb_ = torch.einsum('mnkg,mngqc,mnkgc->mnkq', tr_, seen_, ask_ * 3 ** .5) * p['v.loud'][:, None, None, None];")
    r("bank_[1] = torch.cat([bank_[1], Fe_, (alone_ + o[:, :, None, :, 1]).flatten(2)], 2)", "bank_[1] = torch.cat([bank_[1], Fe_, (alone_ + o[:, :, None, :, 1]).flatten(2), Xs_], 2)")
    r("z(GB * (2 + A) if opts & FOOD else GB)", "z(GB * (2 + A) + GB * (2 + CB) + W)"); r("was_ = l_.sum(2); lampw,", "echow_ = st[5][..., -W:] if st[5].shape[-1] > 6 * GB else torch.zeros(M, n, W); was_ = l_.sum(2); lampw,")
    r("ein(place, p['bank.place'])) if place is not None else torch.ones(M, n, PB, device=DEV, dtype=look.dtype), torch.tanh(ein(torch.cat([lamp_", "ein(place, p['bank.place'])) if place is not None else torch.ones(M, n, PB, device=DEV, dtype=look.dtype), torch.tanh(ein(torch.cat([lamp_")
    r("            if opts & MIND: u_ =", "            if 'bank.look2' in p: u_ = u_ * (1 + p['v.two'][:, :, None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(thing, p['bank.look2']) if thing is not None else p['bank.rest2'][:, None]) - 1))      # a second foot on the look\n            if 'bank.echo' in p: u_ = u_ * (1 + p['v.echo'][:, :, None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(tonew if tone is sound else echow_, p['bank.echo'])) - 1))      # a foot on the echo: the sound of the look before\n            if opts & MIND: u_ =")
    r("qg_ = torch.einsum('mngqc,mnkgc->mngkq', seen_, torch.stack(askb, 2) * 3 ** .5) if food_ else None;", "qg_ = torch.einsum('mngqc,mnkgc->mngkq', seen_, torch.stack(askb, 2) * 3 ** .5) if food_ else None; g_ = p['v.group'][:, None, None, None] > 0; qg_ = torch.cat([torch.where(g_, torch.einsum('mng,mngkq->mnkq', OLDW[0], qg_[:, :, :16]), qg_[:, :, 0])[:, :, None], qg_[:, :, 1:]], 2);")
    def GROUP(p, lg, w):      # the old self as ONE sheet: the sixteen grown ones, listened to as ever, are weighed as a whole against every newborn sheet, by the food each foretold (slot 0 holds the foretelling of the whole)
        on = p['v.group'][:, None, None, None] > 0; plain = lg.softmax(3); head = p['v.group'][:, None, None, None] + math.log(max(GBX - 16, 1)); z = torch.cat([lg[..., :1] - p['bank.trust'][:, None, None, 1:2] + p['bank.trust'][:, None, None, -1:] * (GBX > 16) + head - 1000. * 0, lg[..., 16:]], 3).softmax(3); return torch.where(on, torch.cat([z[..., :1] * w[:, :, None], z[..., 1:]], 3), plain)
    def LISTEN(p, st, Fe0, Fe, Lr, lampw, lampl, did, one, Pd, felt, pb, lw, lk, ex):
        M, n = Fe.shape[:2]; GB = GBX; X = st[5][..., (2 + 4) * GB:] if st[5].shape[-1] > 6 * GB else torch.zeros(M, n, GB * (2 + CB) + 8); on_, off_, F = X[..., :GB], X[..., GB:2 * GB], X[..., 2 * GB:(2 + CB) * GB].view(M, n, GB, CB); D, A = 8, 4
        er = did * one.clamp(max=1)[..., None] * ((Pd * felt[..., None, D + A:D + 2 * A]).sum(3) - felt[..., 16:17]) ** 2; fa = .98 ** (one[..., None] * did); w = (lampw > .5).float(); on_ = torch.where(w > 0, fa * on_ + er, on_); off_ = torch.where(w > 0, off_, fa * off_ + er)
        pbg = pb.view(M, n, GB, CB); F = F * (lk.sigmoid() ** one[..., None])[..., None] + (2 * (1 - (-lw).sigmoid() ** one[..., None]))[..., None] * (1 - (F * pbg).sum(3, keepdim=True)) * pbg
        ln = p['bank.trust'][:, None, 1:]; c = (lampl > .5).float(); two = p['v.acc'][:, None, None]; E_ = (1 - two) * Fe + two * (c * on_ + (1 - c) * off_); old = -p['v.oldsharp'][:, None, None] * Lr + ln; new = -p['bank.trust'][:, None, :1].exp() * E_ - p['v.share'][:, None, None] * p['v.oldsharp'][:, None, None] * Lr + ln
        OLDW[0] = old[..., :16].softmax(2); uo = c * p['v.callold'][:, None, None] + (1 - c) * p['v.restold'][:, None, None]; return uo * old + (1 - uo) * new, torch.cat([on_, off_, F.flatten(2)], 2)
    OLDW = [None]; m.__dict__.update(LISTEN=LISTEN, GROUP=GROUP, OLDW=OLDW, SPY=None); exec(compile(t, 'wide3', 'exec'), m.__dict__)
J = types.ModuleType('plain_wide'); wide(J); import anyroom as Y; Y.J = J
ON, LOOKS = gift.OP, int(os.environ.get('LOOKS', 64)); f = lambda x: ' '.join('%.2f' % float(v) for v in x); CHILD = 'yIL892ADGHKNPRJm'; X = GBX - 16
def words(r): d = dict(n='0', few='2', g='1', h='1', d='1', feet='0', old='0', share='0', s='.3', call='new', rest='new', two='0', echo='0', loud='1', group='0', fam='0', lean='0'); d.update(x.split('=') for x in r.split('/') if '=' in x); return d
def newborn(w, G=X):
    q = torch.Generator().manual_seed(960000 + int(w['d'])); PB = G * 12; u = lambda *z: (torch.rand(*z, generator=q) * 2 - 1) * 3; ear = torch.zeros(6, G); two = torch.zeros(G); S_ = 6 if w['echo'] == '1' else 5; few = [int(c) for c in w['few']]; g, h = float(w['g']), float(w['h'])
    for j in range(G):
        k = few[int(torch.randint(len(few), (1,), generator=q))]
        if 'ears' in w: pick = torch.tensor([int(c) for c in w['ears']]); two[j] = float((pick == 0).sum() > 1); ear[pick, j] = 1.      # the same ears for all, for a look at what can be done at best
        elif w['feet'] == '1': pick = torch.randint(S_, (k,), generator=q); two[j] = float((pick == 0).sum() > 1); ear[pick, j] = 1.
        else: ear[torch.randperm(S_, generator=q)[:k], j] = 1.
    return {'look': u(PB, 8) * g, 'near': torch.zeros(PB, 8), 'place': u(PB, 3), 'lamp': u(PB, 2), 'sound': u(PB, 8), 'past': u(PB, 17) * .6, 'rest': u(PB) * .5, 'ear': (ear[:5] * 4 - 2) * h, 'echo': u(PB, 8), 'v.echo': ear[5], 'pace': torch.stack([u(G) * .5 - .5, u(G) * .8 + .5]), 'look2': u(PB, 8) * g, 'rest2': u(PB) * .5, 'v.two': two * (2 * h if False else 1.)}
def child_of(file, recs):
    ws = [words(r) for r in recs]; p = P0.load([file] * len(recs)); M = len(recs); n = [int(w['n']) for w in ws]; b = [newborn(w) for w in ws]; os_ = p['bank.trust'][:, 0].exp().clone(); ln = p['bank.trust'][:, 1:].mean(1, keepdim=True); v = lambda k, fn=float: torch.tensor([fn(w[k]) for w in ws])
    if X:
        for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 1)
        for k in ('ear', 'pace'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 2)
        p['bank.trust'] = torch.cat([p['bank.trust'], torch.where(torch.arange(X)[None] < torch.tensor(n)[:, None], ln + v('lean')[:, None], torch.tensor(-1e9))], 1)
        p['bank.look2'] = torch.cat([torch.zeros(M, 192, 8), torch.stack([x['look2'] for x in b])], 1); p['bank.rest2'] = torch.cat([torch.zeros(M, 192), torch.stack([x['rest2'] for x in b])], 1); p['v.two'] = torch.cat([torch.zeros(M, 16), torch.stack([x['v.two'] for x in b])], 1); p['bank.echo'] = torch.cat([torch.zeros(M, 192, 8), torch.stack([x['echo'] for x in b])], 1); p['v.echo'] = torch.cat([torch.zeros(M, 16), torch.stack([x['v.echo'] for x in b])], 1)
    p['bank.trust'][:, 0] = v('s').log(); p['bank.mear'] = torch.zeros(M, GBX); p['bank.mind'] = torch.zeros(M, GBX * 12, 176); p.update({'v.oldsharp': os_, 'v.share': v('share'), 'v.fam': v('fam'), 'v.acc': v('two'), 'v.loud': v('loud'), 'v.group': v('group'), 'v.callold': v('call', lambda s: float(s == 'old')), 'v.restold': v('rest', lambda s: float(s == 'old'))}); al = v('old') > 0; p['v.callold'][al] = 1.; p['v.restold'][al] = 1.; return p
@torch.no_grad()
def right(p, M, rm, N, SHEET, by=False):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, SHEET, True, floors=(.2,), T=LOOKS); r = torch.stack(keep[0].right).float().view(LOOKS, M, N).mean(2); return (r[LOOKS // 2:].mean(0), torch.stack([x.mean(0) for x in r.split(LOOKS // 8)])) if by else r[LOOKS // 2:].mean(0)
@torch.no_grad()
def twowords(p, M, N, SHEET):      # the room of two words, one after the other: right on word pairs heard before, and on pairs heard for the first time (from look 40)
    keep = []
    class Q(RL.Words):
        def start(s): super().start(); s.ok_ = []; keep.append(s)
        def step(s, a): b = s.best.clone(); out = super().step(a); s.ok_.append(out[1] == b); return out
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, SHEET, True, floors=(.2,)); w = keep[0]; ok, fr = torch.stack(w.ok_).float()[40:], torch.stack(w.fresh).float()[40:]; g = lambda m: ((ok * m).view(24, M, N).sum((0, 2)) / m.view(24, M, N).sum((0, 2)).clamp(min=1)); return g(1 - fr), g(fr)
if __name__ == '__main__':
    N, SHEET, ROOMS, REC, FILES = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3].split(','), ARG[4].split(','); print(time.strftime('%H:%M:%S'), 'lives', N, 'looks', LOOKS, 'sheets', GBX, flush=True); [print('  recipe', i, r) for i, r in enumerate(REC)]; UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]
    for file in FILES:
        M = len(REC); p = child_of(file, REC); print(file.split('/')[-1].replace('_yIL892ADGHKNPRJm', ''), flush=True); A = []
        for rm in ROOMS:
            if rm == 'words': a_, b_ = twowords(p, M, N, SHEET); print('   two words, pair heard before     ', f(a_)); print('   two words, pair never heard before', f(b_), time.strftime('%H:%M:%S'), flush=True); continue
            if rm in ('child', 'unseen') or rm.startswith('room:'):
                ks = CHILD if rm == 'child' else UN if rm == 'unseen' else rm[5:]; r = []
                for k in ks:
                    with torch.no_grad(): r.append(Y.lives(p, [(k, N)], ON, 515002, True, floors=(.2,))[k][0])
                    if rm.startswith('room:'): print('   room', k, f(r[-1]), flush=True)
                if len(ks) > 1: print('  ', rm.ljust(7), f(torch.stack(r).mean(0)), time.strftime('%H:%M:%S'), flush=True)
                continue
            r = right(p, M, rm, N, SHEET); A.append(r); print('  ', rm.ljust(4), f(r), flush=True)
        if len(A) > 1: print('   MEAN   ', f(torch.stack(A).mean(0)), time.strftime('%H:%M:%S'), flush=True)
