# seat na, 12-30, second wall: many ways of listening and of being born side by side, nothing learnt.  Every copy its own recipe, words joined by '/':   n=48/few=2/d=7/fam=2 ...
#   n newborn sheets (16 grown ones stay)   few ears each opens, by lot from the digits   g loudness of the look wires   h how hard ears open or shut   d dice   feet=1: ears drawn WITH return, a second foot on the look is a second set of wires, multiplied (a cell may stand twice on one sense)
#   ears=013 the very ears for every newborn sheet (0 look 1 place 2 lamp 3 sound 4 past; 00 the look twice)
#   old=1 the old trust alone   share=x the old reckoning added to the new   s sharpness   call=old / rest=old  the old trust only when the lamp is on / off   two=1 a reckoning of its own for lamp on and lamp off   fam=x a sheet is heard the more the better it knows this very scene (a row that learns to answer 'yes, I have been here')
# GBX=(16 + most) python born3.py N SHEET ROOMS RECIPE,RECIPE.. BRAIN[,BRAIN..]     ROOMS: pairs SP, three SPN, child, unseen, or room:X for the letter X
import sys, os, time, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; GBX = int(os.environ.get('GBX', 16)); os.environ.setdefault('CPU', '1')
import gift, plain_5 as P0, infant2 as I, types, torch, roomLot as RL; torch.set_num_threads(int(os.environ.get('TH', 6))); CB = 12
def wide(m):
    t = open(gift.G / 'plain_5.py', encoding='utf-8').read(); m.__file__ = P0.__file__
    def r(a, b, k=1): nonlocal t; assert t.count(a) == k, (a[:80], t.count(a)); t = t.replace(a, b)
    r('BANK, GB, CB, PB, LAMB = 268435456, 16, 12, 192, .98', f'BANK, GB, CB, PB, LAMB = 268435456, {GBX}, 12, {GBX * 12}, {os.environ.get("FADE", ".98")}')
    r("Fe_ if food_ else Fe_; tr_ = " if False else "if food_ else Fe_; tr_ = (-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2);", "if food_ else Fe_; tr_, Xs_ = LISTEN(p, st, Fe0_, Fe_, Lr, lampw, lampl, did, one_, Pd_, felt, pb, lw_, lk_, ex);")
    r("Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:].view(M, n, GB, A))", "Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:(2 + A) * GB].view(M, n, GB, A))")
    r("one_ = torch.ones_like(store) if not timed else el;", "Fe0_ = Fe_; one_ = torch.ones_like(store) if not timed else el;")
    r("qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5);", "ask_ = torch.stack(askb, 2); fam_ = torch.einsum('mngc,mnkgc->mnkg', Xs_[..., 2 * GB:].view(M, n, GB, CB), ask_); tr_ = (tr_[:, :, None] + p['v.fam'][:, None, None, None] * fam_).softmax(3); SPY.append(tr_) if SPY is not None else None; qb_ = torch.einsum('mnkg,mngqc,mnkgc->mnkq', tr_, seen_, ask_ * 3 ** .5);")
    r("bank_[1] = torch.cat([bank_[1], Fe_, (alone_ + o[:, :, None, :, 1]).flatten(2)], 2)", "bank_[1] = torch.cat([bank_[1], Fe_, (alone_ + o[:, :, None, :, 1]).flatten(2), Xs_], 2)")
    r("z(GB * (2 + A) if opts & FOOD else GB)", "z(GB * (2 + A) + GB * (2 + CB))")
    r("ein(place, p['bank.place'])) if place is not None else torch.ones(M, n, PB, device=DEV, dtype=look.dtype), torch.tanh(ein(torch.cat([lamp_", "ein(place, p['bank.place'])) if place is not None else torch.ones(M, n, PB, device=DEV, dtype=look.dtype), torch.tanh(ein(torch.cat([lamp_")
    r("            if opts & MIND: u_ =", "            if 'bank.look2' in p: u_ = u_ * (1 + p['v.two'][:, :, None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(thing, p['bank.look2']) if thing is not None else p['bank.rest2'][:, None]) - 1))      # a second foot on the look\n            if opts & MIND: u_ =")
    def LISTEN(p, st, Fe0, Fe, Lr, lampw, lampl, did, one, Pd, felt, pb, lw, lk, ex):
        M, n = Fe.shape[:2]; GB = GBX; X = st[5][..., (2 + 4) * GB:] if st[5].shape[-1] > 6 * GB else torch.zeros(M, n, GB * (2 + CB)); on_, off_, F = X[..., :GB], X[..., GB:2 * GB], X[..., 2 * GB:].view(M, n, GB, CB); D, A = 8, 4
        er = did * one.clamp(max=1)[..., None] * ((Pd * felt[..., None, D + A:D + 2 * A]).sum(3) - felt[..., 16:17]) ** 2; fa = .98 ** (one[..., None] * did); w = (lampw > .5).float(); on_ = torch.where(w > 0, fa * on_ + er, on_); off_ = torch.where(w > 0, off_, fa * off_ + er)
        pbg = pb.view(M, n, GB, CB); F = F * (lk.sigmoid() ** one[..., None])[..., None] + (2 * (1 - (-lw).sigmoid() ** one[..., None]))[..., None] * (1 - (F * pbg).sum(3, keepdim=True)) * pbg
        ln = p['bank.trust'][:, None, 1:]; c = (lampl > .5).float(); two = p['v.acc'][:, None, None]; E_ = (1 - two) * Fe + two * (c * on_ + (1 - c) * off_); E_ = torch.stack([torch.cat([E_[i, :, :16], E_[i, :, 16:].roll(int(p['v.roll'][i]), 1)], 1) for i in range(M)]); old = -p['v.oldsharp'][:, None, None] * Lr + ln; new = -p['bank.trust'][:, None, :1].exp() * E_ - p['v.share'][:, None, None] * p['v.oldsharp'][:, None, None] * Lr + ln
        uo = c * p['v.callold'][:, None, None] + (1 - c) * p['v.restold'][:, None, None]; return uo * old + (1 - uo) * new, torch.cat([on_, off_, F.flatten(2)], 2)
    m.__dict__.update(LISTEN=LISTEN, SPY=None); exec(compile(t, 'wide3', 'exec'), m.__dict__)
J = types.ModuleType('plain_wide'); wide(J); import anyroom as Y; Y.J = J
ON, LOOKS = gift.OP, int(os.environ.get('LOOKS', 64)); f = lambda x: ' '.join('%.2f' % float(v) for v in x); CHILD = 'yIL892ADGHKNPRJm'; X = GBX - 16
def words(r): d = dict(n='0', few='2', g='1', h='1', d='1', feet='0', old='0', share='0', s='.3', call='new', rest='new', two='0', fam='0', lean='0', roll='0'); d.update(x.split('=') for x in r.split('/') if '=' in x); return d
def newborn(w, G=X):
    q = torch.Generator().manual_seed(960000 + int(w['d'])); PB = G * 12; u = lambda *z: (torch.rand(*z, generator=q) * 2 - 1) * 3; ear = torch.zeros(5, G); two = torch.zeros(G); few = [int(c) for c in w['few']]; g, h = float(w['g']), float(w['h'])
    for j in range(G):
        k = few[int(torch.randint(len(few), (1,), generator=q))]
        if 'ears' in w: pick = torch.tensor([int(c) for c in w['ears']]); two[j] = float((pick == 0).sum() > 1); ear[pick, j] = 1.      # the same ears for all, for a look at what can be done at best
        elif w['feet'] == '1': pick = torch.randint(5, (k,), generator=q); two[j] = float((pick == 0).sum() > 1); ear[pick, j] = 1.
        else: ear[torch.randperm(5, generator=q)[:k], j] = 1.
    return {'look': u(PB, 8) * g, 'near': torch.zeros(PB, 8), 'place': u(PB, 3), 'lamp': u(PB, 2), 'sound': u(PB, 8), 'past': u(PB, 17) * .6, 'rest': u(PB) * .5, 'ear': (ear * 4 - 2) * h, 'pace': torch.stack([u(G) * .5 - .5, u(G) * .8 + .5]), 'look2': u(PB, 8) * g, 'rest2': u(PB) * .5, 'v.two': two * (2 * h if False else 1.)}
def child_of(file, recs):
    ws = [words(r) for r in recs]; p = P0.load([file] * len(recs)); M = len(recs); n = [int(w['n']) for w in ws]; b = [newborn(w) for w in ws]; os_ = p['bank.trust'][:, 0].exp().clone(); ln = p['bank.trust'][:, 1:].mean(1, keepdim=True); v = lambda k, fn=float: torch.tensor([fn(w[k]) for w in ws])
    if X:
        for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 1)
        for k in ('ear', 'pace'): p['bank.' + k] = torch.cat([p['bank.' + k], torch.stack([x[k] for x in b])], 2)
        p['bank.trust'] = torch.cat([p['bank.trust'], torch.where(torch.arange(X)[None] < torch.tensor(n)[:, None], ln + v('lean')[:, None], torch.tensor(-1e9))], 1)
        p['bank.look2'] = torch.cat([torch.zeros(M, 192, 8), torch.stack([x['look2'] for x in b])], 1); p['bank.rest2'] = torch.cat([torch.zeros(M, 192), torch.stack([x['rest2'] for x in b])], 1); p['v.two'] = torch.cat([torch.zeros(M, 16), torch.stack([x['v.two'] for x in b])], 1)
    p['bank.trust'][:, 0] = v('s').log(); p['bank.mear'] = torch.zeros(M, GBX); p['bank.mind'] = torch.zeros(M, GBX * 12, 176); p.update({'v.oldsharp': os_, 'v.share': v('share'), 'v.fam': v('fam'), 'v.roll': v('roll'), 'v.acc': v('two'), 'v.callold': v('call', lambda s: float(s == 'old')), 'v.restold': v('rest', lambda s: float(s == 'old'))}); al = v('old') > 0; p['v.callold'][al] = 1.; p['v.restold'][al] = 1.; return p
@torch.no_grad()
def right(p, M, rm, N, SHEET, by=False):
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O))) if len(c) < 3 else type('q', (RL.Lot3,), dict(three=tuple(c)))
    class Q(base):
        def start(s): super().start(); keep.append(s)
    I.WORLDS['~'] = Q; Y.lives(p, [('~', N)], ON, SHEET, True, floors=(.2,), T=LOOKS); r = torch.stack(keep[0].right).float().view(LOOKS, M, N).mean(2); return (r[LOOKS // 2:].mean(0), torch.stack([x.mean(0) for x in r.split(LOOKS // 8)])) if by else r[LOOKS // 2:].mean(0)
if __name__ == '__main__':
    N, SHEET, ROOMS, REC, FILES = int(ARG[0]), int(ARG[1]), ARG[2].split(','), ARG[3].split(','), ARG[4].split(','); print(time.strftime('%H:%M:%S'), 'lives', N, 'looks', LOOKS, 'sheets', GBX, flush=True); [print('  recipe', i, r) for i, r in enumerate(REC)]; UN = [k for k in I.WORLDS if k not in CHILD + '~' and ord(k) < 0x2000]
    for file in FILES:
        M = len(REC); p = child_of(file, REC); print(file.split('/')[-1].replace('_yIL892ADGHKNPRJm', ''), flush=True); A = []
        for rm in ROOMS:
            if rm in ('child', 'unseen') or rm.startswith('room:'):
                ks = CHILD if rm == 'child' else UN if rm == 'unseen' else rm[5:]; r = []
                for k in ks:
                    with torch.no_grad(): r.append(Y.lives(p, [(k, N)], ON, 515002, True, floors=(.2,))[k][0])
                    if rm.startswith('room:'): print('   room', k, f(r[-1]), flush=True)
                if len(ks) > 1: print('  ', rm.ljust(7), f(torch.stack(r).mean(0)), time.strftime('%H:%M:%S'), flush=True)
                continue
            r = right(p, M, rm, N, SHEET); A.append(r); print('  ', rm.ljust(4), f(r), flush=True)
        if len(A) > 1: print('   MEAN   ', f(torch.stack(A).mean(0)), time.strftime('%H:%M:%S'), flush=True)
