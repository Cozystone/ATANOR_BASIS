"""The board that links the senses two by two (12-30, seat na; asked for by the lead).  python give_pairs.py [FOLDER]: whole_gift/ (the old self kept as one voice) with, beside it or in place of newborn sheets, one PATCH for every two senses:
   L the look of the thing (eight numbers and one for "no thing: rest"), P where it stands (three places and rest), A the lamp, S the sound now, E the sound of the look before, N the sound that came with the touch (LN: what a thing is called; read backwards it gives the name)
   PATCHES (default)  L P LL LP LA LS PA PS LE PE      (pairs without the thing say the same of every choice and are left out; three senses together are NOT given)
A patch is a plain outer product of the raw numbers: no wires, no lot, nothing learnt.  What was thought after an act (the same content as in every sheet) is laid over it by its own surprise, and it is listened to by the food it foretold in this life, against the old self as a whole.
Honest name: an organ we give, as we are born with places in the brain where the senses meet.   Environment: PAIRS=1, SHEETS=16 (no newborn sheets), PACE0/PACE1 (how firmly it writes, how long it keeps), LOUDP (how loudly it is read)"""
import sys; from pathlib import Path; HERE = Path(__file__).parent; SRC = HERE / 'whole_gift'; OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'pair_gift'); OUT.mkdir(exist_ok=True)
s = open(SRC / 'plain_5.py', encoding='utf-8', newline='').read()
def R(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
R("WHOLE = GB > 16 and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); G1 = GB + WHOLE", '''PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); NUM = dict(L=D + 1, P=A, A=2, S=W, E=W, N=W, C=1); NAMES = int(os.environ.get('NAMES', 0)); NW = W * NUM['L'] ** 2 * (NAMES > 0); KEEPN = float(os.environ.get('KEEPN', .999)); assert NAMES or not any('C' in x for x in PAT)
WHOLE = (GB > 16 or VP > 0) and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); GV = GB + VP; G1 = GV + WHOLE; PACE0, PACE1, LOUDP = (float(os.environ.get(k, v)) for k, v in (('PACE0', .5), ('PACE1', 3), ('LOUDP', 1)))
PC = [math.prod(NUM[c] for c in x) for x in PAT]; CUT = [sum(PC[:i]) for i in range(VP + 1)]; O1 = GB + G1 + G1 * A; WIDTH5 = O1 + (GV + (W + Q * CUT[-1] if VP else 0) if GV > 16 else 0)      # st[5]: old reckoning | food reckoning | foretellings | how much each voice was heard | the sound before | what lies on the patches
def two(thing): u = thing / (thing.square().sum(-1, keepdim=True) + .01).sqrt(); return (u[..., None] * u[..., None, :]).flatten(-2)      # a look times itself: which colour with which shape (64 cells)
def names(st, look):      # the board read backwards: the sound that came with a touch of a thing that looks so (M n .. 8)
    S = st[5][..., -4 - NW:-4].view(*st[5].shape[:2], W, -1)[..., :D * D]; return torch.einsum('mnwc,mn...c->mn...w', S, two(look))
def patches(thing, place, rest, lamp, tone, before, now, called=None):
    """what every patch hears of one choice: thing (None: rest), place one-hot over three, rest 0/1 (M n 1), lamp (M n 1), the sound now, the sound before, and N: the sound that is heard at this very look (when a thing is touched, the sound that came with the touch: its name; asked for by the speech seat, 12-30 04:42) -> (M n cells)"""
    unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); f = dict(L=torch.cat([unit(thing), rest], -1), P=torch.cat([place, rest], -1), A=torch.cat([lamp, 1 - lamp], -1), S=unit(tone), E=unit(before), N=unit(now), C=called); out = []
    for x in PAT:
        u = f[x[0]]
        for c in x[1:]: u = (u[..., None] * f[c][..., None, :]).flatten(-2)
        out.append(u)
    return torch.cat(out, -1)
def each(S, u): return torch.stack([torch.einsum('mnqc,mn...c->mn...q', S[..., CUT[v]:CUT[v + 1]], u[..., CUT[v]:CUT[v + 1]]) for v in range(VP)], 2)      # what every patch answers by itself: M n V .. Q''')
WID = [("if GB == 16 or 'bank.trust' not in sd: return sd", "if GV == 16 or 'bank.trust' not in sd: return sd"),
 ("    if n <= 0: return sd\n", '''    if VP and 'pair.pace' not in sd: sd['pair.pace'], sd['pair.trust'] = torch.tensor([[PACE0], [PACE1]]).expand(2, VP).clone(), t[1:].mean().expand(VP).clone()
    if n <= 0:
        if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3); sd['bank.trust'] = t
        return sd
''')]
for a, b in WID: R(a, b)
R("ln = p['bank.trust'][:, None, 1:]; s = p", "ln = p['bank.trust'][:, None, 1:]; ln = torch.cat([ln, p['pair.trust'][:, None]], 2) if VP else ln; s = p")
R("ln - s * Fe[..., :GB], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GB:]", "ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]")
R("torch.cat([z[..., :16] + z[..., GB:] * own, z[..., 16:GB]], 2).detach()", "torch.cat([z[..., :16] + z[..., GV:] * own, z[..., 16:GV]], 2).detach()")
R("def trusted(st): return st[5][..., -GB:] if GB > 16 else st[5][..., GB:2 * GB]", "def trusted(st): return torch.cat([st[5][..., O1:O1 + GV], *((st[5][..., -1:],) if VP else ())], -1) if GV > 16 else st[5][..., GB:2 * GB]")
R("z(GB + G1 + G1 * A + GB * (GB > 16) if opts & FOOD else GB)", "z(WIDTH5 if opts & FOOD else GB)")
R("if g >= GB: return st\n", "if g >= GB and st[5].shape[-1] >= WIDTH5: return st\n"); R("torch.cat([o[..., :g], z(GB - g + G1 + G1 * A + GB)], 2)", "torch.cat([o[..., :g], z(WIDTH5 - g)], 2)")
# the beat
R("food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5];", "food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5]; all5_ = st[5];")
R("tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE", '''tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE''')
R("        qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5);", '''        if VP:
            if NAMES:      # what a thing is called: the sound that came with its touch, laid over its look by surprise; only when a thing was touched and there was a sound.  C: how well a thing's own sound goes with what is heard now (1: it is being called)
                Sn_ = all5_[..., -4 - NW:-4].view(M, n, W, -1).clone(); un_ = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); k2_ = two(felt[..., :D]) * (1 - rested) * did; had_ = torch.einsum('mnwc,mnc->mnw', Sn_[..., :D * D], k2_); cw_ = (un_(had_) * un_(tonew)).sum(-1, keepdim=True).clamp(min=0); Sn_ = Sn_ * KEEPN; Sn_[..., :D * D] = Sn_[..., :D * D] + (un_(sound) - had_)[..., None] * k2_[..., None, :] * (sound.square().sum(-1) > 0).to(sound.dtype)[..., None, None]; call_ = [(un_(torch.einsum('mnwc,mnc->mnw', Sn_[..., :D * D], two(look[:, :, k_]))) * un_(sound)).sum(-1, keepdim=True).clamp(min=0) for k_ in range(K)] + [torch.zeros_like(cw_)]
            else: cw_, call_ = None, [None] * (K + 1)
            assert food_; ech_, Sp_ = all5_[..., O1 + GV:O1 + GV + W], all5_[..., O1 + GV + W:].view(M, n, Q, CUT[-1]); tp_ = patches(felt[..., :D], e_, rested, lampw, tonew, ech_, sound, cw_); lp_ = lambda j_, x_: (x_[..., None] + p['pair.pace'][:, None, j_]).repeat_interleave(torch.tensor(PC, device=x_.device), 2)[:, :, None]; ow_ = one_[..., None, None]
            sur_ = (post[:, :, None] - each(Sp_, tp_)).repeat_interleave(torch.tensor(PC, device=look.device), 2).transpose(2, 3); Sp_ = Sp_ * lp_(1, lg_[..., 1]).sigmoid() ** ow_ + 2 * (1 - (-lp_(0, lg_[..., 0])).sigmoid() ** ow_) * sur_ * tp_[:, :, None]
            zero_ = torch.zeros_like(rested); aq_ = torch.stack([patches(look[:, :, k_], eye_[k_].expand(M, n, K), zero_, lampl, sound, tonew, sound, call_[k_]) for k_ in range(K)] + [patches(torch.zeros_like(look[:, :, 0]), torch.zeros(M, n, K, device=DEV, dtype=look.dtype), zero_ + 1, lampl, sound, tonew, sound, call_[K])], 2); qp_ = each(Sp_, aq_) * 3 ** .5 * LOUDP
        qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_[..., :GB], seen_, torch.stack(askb, 2) * 3 ** .5); qb_ = qb_ + torch.einsum('mng,mngkq->mnkq', tr_[..., GB:], qp_) if VP else qb_;''')
R("qg_ = torch.cat([qg_, torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_;", "qg_ = torch.cat([qg_, *((qp_,) if VP else ()), torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_;")
# a life begun without the board goes on with it (12-30 05:05): what the old memory does not hold yet is blank
R("all5_ = st[5]; Lr, Fe_, Pd_", "all5_ = torch.nn.functional.pad(st[5], (0, WIDTH5 - st[5].shape[-1])) if VP and food_ and st[5].shape[-1] == GB else st[5]; Lr = all5_; Lr, Fe_, Pd_")
# letting go (12-30 04:45): a life that goes on carries the board and the reckoning of the last room into the next, and believes them.  When the act just taken turned out far worse than foretold, against how badly the foretelling has been missing LATELY (four more numbers of state: the missing, squared and fading by .95 a look; how many looks went into it, with a prior of two looks that missed by 2; the evidence so far that the room has changed, used by the second form only; what was left at this look, for the push), what lies on the board and the reckoning of who was right fade at once by exp(-LETGO).  The old self is not touched.  LETGO=0: as before
R("def patches(thing,", '''LETGO, DOOR = float(os.environ.get('LETGO', 0)), float(os.environ.get('DOOR', 3)); LETNUM = [float(x) for x in os.environ.get('LETNUM', '').split(',') if x]      # LETNUM=1.33,.23,.836 : the form without a chosen number, for one brain: how far a new life of childhood misses (squared), how many looks that is worth, how much of the last looks is kept (measured by door3.py)
def belief(p, Fe):      # how much every voice is believed: sheets, patches, the old self as one
    ln = torch.cat([p['bank.trust'][:, None, 1:], p['pair.trust'][:, None]], 2); s = p['bank.trust'][:, None, :1].exp(); return torch.cat([ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]], 2).softmax(2)
def let_go(p, Fe, Pd, felt, did, late):      # -> what is left of the board and of the reckoning (M n 1), and how it has been missing lately
    E = ((belief(p, Fe)[..., None] * Pd).sum(2) * felt[..., D + A:D + 2 * A]).sum(2, keepdim=True); got = felt[..., 16:17]; m = (E - got) ** 2 * did; R_, n_, c_ = late.split(1, -1); L = p['pair.let'][:, None] if 'pair.let' in p else torch.tensor([0., 0., 1 / 64, LETNUM[0], *LETNUM, 1., 0.], device=felt.device)[None, None] if LETNUM else None
    if L is None or L.shape[-1] == 2:      # the first form, two chosen numbers: how much, and from where on
        k, a = (L[..., :1], L[..., 1:]) if L is not None else (LETGO, DOOR); far = m / ((R_ + 4) / (n_ + 2) + .3) * (E > got); g_ = (-k * ((far - a) / 2 + .5).clamp(min=0, max=1)).exp(); return g_.detach(), torch.cat([.95 ** did * R_ + m, .95 ** did * n_ + did, c_], -1).detach()
    # the second form (12-30 05:12), no chosen number: how likely is it that the room has changed, given how far it missed; just so much is let go.  h how often rooms changed in its childhood (one in 64 looks); v how far it misses when all is new, r0 = v; n0 how sure that is at birth, keep how fast "lately" fades: measured for every brain in the rooms of its childhood (door2.py).  Ten numbers a copy: Student's law; nine: Gauss's.  one: only when it is worse than foretold.  add: the evidence of look after look is summed, never below nothing (Page 1954), else every look is judged by itself
    #   a change point reckoned look by look: Adams & MacKay 2007; the short form with one run length: Nassar, Wilson, Heasly & Gold 2010; large surprise as the call to start afresh: Yu & Dayan 2005, Bouret & Sara 2005 (looked up 12-30)
    #   tail: how far it usually misses is itself only known from a few looks, so a big miss is less of a wonder (Student's law with as many degrees as looks it rests on; the exact form of Adams & MacKay for an unknown spread), else Gauss's
    h, v, r0, n0, keep, one, add = (x[..., None] for x in L[..., 2:9].unbind(-1)); s2 = (R_ + r0 * n0) / (n_ + n0); law = lambda nu, s_: torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - .5 * (nu * s_).log() - (nu + 1) / 2 * torch.log1p(m / (nu * s_)); l_ = (law(n0, v) - law(n_ + n0, s2) if L.shape[-1] == 10 else .5 * (s2 / v).log() + m / 2 * (1 / s2 - 1 / v)) * did; l_ = torch.where((one > 0) & (E <= got), l_.clamp(max=0), l_); c_ = torch.where(add > 0, (c_ + l_).clamp(min=0), l_); w_ = (c_ + (h / (1 - h)).log()).sigmoid() * did; left = (1 - w_) * keep ** did
    return (1 - w_).detach(), torch.cat([left * R_ + m, left * n_ + did, c_ * (1 - w_)], -1).detach()
def patches(thing,''')
R("        Lr = (LAMB ** one_[..., None] * Lr + did *", "        leave_, late_ = let_go(p, Fe_, Pd_, felt, did, all5_[..., -4:-1]) if VP and food_ and (LETGO or LETNUM or 'pair.let' in p) else (None, all5_[..., -4:-1])\n        Lr = (LAMB ** one_[..., None] * Lr + did *")
R("tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE", "Fe_ = Fe_ * leave_ if leave_ is not None else Fe_; tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE")
R("            sur_ = (post[:, :, None] - each(Sp_, tp_))", "            Sp_ = Sp_ * leave_[..., None] if leave_ is not None else Sp_\n            sur_ = (post[:, :, None] - each(Sp_, tp_))")
R("(W + Q * CUT[-1] if VP else 0) if GV > 16 else 0)", "(W + Q * CUT[-1] + NW + 4 if VP else 0) if GV > 16 else 0)"); R("all5_[..., O1 + GV + W:].view(M, n, Q, CUT[-1])", "all5_[..., O1 + GV + W:O1 + GV + W + Q * CUT[-1]].view(M, n, Q, CUT[-1])")
R("*((tr_,) if GB > 16 else ())], 2)", "*((tr_,) if GV > 16 else ()), *((tonew, Sp_.flatten(2)) if VP else ())], 2)")
R("*((tonew, Sp_.flatten(2)) if VP else ())], 2)", "*((tonew, Sp_.flatten(2), *((Sn_.flatten(2),) if NAMES else ()), late_, leave_ if leave_ is not None else torch.ones_like(late_[..., :1])) if VP else ())], 2)")
open(OUT / 'plain_5.py', 'w', encoding='utf-8', newline='').write(s); print('written', OUT / 'plain_5.py')
# ---------------------------------------------------------------- learning: the patches have no wires, so only what is laid on them (the thought after an act, the two gates) and what is read off them carries a push.  Written with inner products over time: a patch at look t is the sum of what was laid at every look before, so nothing of its size has to be kept
P5 = s; s = open(SRC / 'engine.py', encoding='utf-8', newline='').read()
R("FEET2 = GB > 16", "FEET2 = GB > 16; PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); GV = GB + VP")
R("('bank.two', (GB,)), ('bank.old', (2,))] if FEET2 else [])", "('bank.two', (GB,))] if FEET2 else []) + ([('bank.old', (2,))] if GV > 16 else []) + ([('pair.pace', (2, VP)), ('pair.trust', (VP,))] if VP else [])")
i, j = P5.index('PAT = os.environ.get'), P5.index('def patches('); head = P5[i:j]; i = s.index('WHOLE = GB > 16 and'); j = s.index('def newborn_sheets'); s = s[:i] + head + s[j:]
for a, b in WID: R(a, b)
R("if GB > 16 else ()))", "if GV > 16 else ()))")
R("e(M, N, GB) if FT is None else FT.reshape(M, N, GB).float().contiguous().clone()", "e(M, N, GB) if FT is None else FT[..., :GB].reshape(M, N, GB).float().contiguous().clone()")
R("; q2 = torch.where((bk & ~bo)[..., None], qb, q2)", """
            if VP: JL, PL = J[..., P:].detach().clone().requires_grad_(), p['pair.pace'].detach().clone().requires_grad_()
            if VP:
                with torch.enable_grad(): BO = board(JL, X, FT[..., GB:GV].float(), PL, EL, FT[..., GV].float())
                qb = qb + BO.detach()
            q2 = torch.where((bk & ~bo)[..., None], qb, q2)""")
R("        if k_.startswith('bank.'): g[k_] = torch.zeros_like(p[k_])\n", "        if k_.startswith(('bank.', 'pair.')): g[k_] = torch.zeros_like(p[k_])\n")
R("del SB; dJB[..., PB:PB + 2] = dGB.sum(2); on_ = bk.float()", """del SB; dJB[..., PB:PB + 2] = dGB.sum(2); on_ = bk.float()
    if VP: torch.autograd.backward(BO, ((dq2 if r3 is None else torch.where(bo, torch.bmm(DZK, r3), dq2)) * bk).view(M, N, TK, Q)); dJB[..., PB:] += JL.grad; g['pair.pace'] = PL.grad; del BO""")
R("def push(th, X, a, lp0,", '''def board(JL, X, tau, pace, EL, left):
    """what the patches answer (M N TK Q).  JL (M N 2+Q): the two gates and the thought after an act, before their curves; X (M T b NX): what was seen and felt; tau (M T b VP): how much each patch was heard; left (M T b): what was left of the board at this look when something sure had failed (1: nothing was let go)"""
    assert not any('C' in x for x in PAT), 'learning with the sense of being called is not written yet'; M, T, b = X.shape[:3]; X = X.transpose(1, 2).float(); t_ = lambda x: x.view(M, T, b, -1).transpose(1, 2); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); back = lambda x, k: torch.cat([torch.zeros_like(x[:, :, :k]), x[:, :, :-k]], 2)
    snd, lam, felt = X[..., 24:32], X[..., 33:34], X[..., 34:51]; rest = felt[..., D + K:D + K + 1]; s1 = unit(back(snd, 1)); lt = back(lam, 1); touch = dict(L=torch.cat([unit(felt[..., :D]), rest], -1), P=torch.cat([felt[..., D:D + K], rest], -1), A=torch.cat([lt, 1 - lt], -1), S=s1, E=back(s1, 1), N=unit(snd))
    z = torch.zeros(M, b, T, 1, device=X.device); lk = torch.cat([unit(X[..., :24].reshape(M, b, T, K, D)), torch.zeros(M, b, T, K, 1, device=X.device)], -1); ask = dict(L=torch.cat([lk, f_.one_hot(torch.tensor([D]), D + 1).float().to(X.device).expand(M, b, T, 1, D + 1)], 3), P=torch.eye(A, device=X.device).expand(M, b, T, A, A), A=torch.cat([lam, 1 - lam], -1), S=unit(snd), E=s1, N=unit(snd))
    TT = {c: touch[c] @ touch[c].transpose(2, 3) for c in touch}; TA = {c: torch.einsum('mbtkc,mbsc->mbtks', ask[c], touch[c]) if ask[c].dim() == 5 else (ask[c] @ touch[c].transpose(2, 3))[:, :, :, None] for c in ask}      # who was how like whom: a touch later by a touch before, a question by a touch before
    lg, post = t_(JL[..., :2]), torch.tanh(t_(JL[..., 2:])); on = t_(EL.reshape(M, T * b, 1)); go = left.transpose(1, 2)[..., None].clamp(min=1e-30).log(); out = 0.; low = torch.ones(T, T, device=X.device).tril()
    for v, x in enumerate(PAT):
        G, H_ = 1., 1.
        for c in x: G, H_ = G * TT[c], H_ * TA[c]
        ck = (f_.logsigmoid(lg[..., 1:] + pace[:, 1, v].view(M, 1, 1, 1)) * on + go).cumsum(2); w = 2 * (1 - (on * f_.logsigmoid(-lg[..., :1] - pace[:, 0, v].view(M, 1, 1, 1))).exp()); fade = (ck - ck.transpose(2, 3))      # fade[t, s]: what is left at t of what was laid at s
        before_ = (torch.cat([torch.zeros_like(fade[:, :, :1]), fade[:, :, :-1]], 2) + go).clamp(max=0).exp() * low.tril(-1); e = torch.linalg.solve_triangular(torch.eye(T, device=X.device) + before_ * w.transpose(2, 3) * G, post, upper=False, unitriangular=True)
        out = out + tau[..., v].transpose(1, 2)[..., None, None] * ((fade.clamp(max=0).exp() * low * w.transpose(2, 3))[:, :, :, None] * H_ @ e[:, :, None])
    return (out * 3 ** .5 * LOUDP).transpose(1, 2).reshape(M, T * b, K + 1, Q)
def push(th, X, a, lp0,''')
open(OUT / 'engine.py', 'w', encoding='utf-8', newline='').write(s); print('written', OUT / 'engine.py')
for f in ('bank.cu', 'joint.cu', 'anyroom.py'): open(OUT / f, 'w', encoding='utf-8', newline='').write(open(SRC / f, encoding='utf-8', newline='').read())
