"""The board that links the senses two by two (12-30, seat na; asked for by the lead).  python give_pairs.py [FOLDER]: whole_gift/ (the old self kept as one voice) with, beside it or in place of newborn sheets, one PATCH for every two senses:
   L the look of the thing (eight numbers and one for "no thing: rest"), P where it stands (three places and rest), A the lamp, S the sound now, E the sound of the look before
   PATCHES (default)  L P LL LP LA LS PA PS LE PE      (pairs without the thing say the same of every choice and are left out; three senses together are NOT given)
A patch is a plain outer product of the raw numbers: no wires, no lot, nothing learnt.  What was thought after an act (the same content as in every sheet) is laid over it by its own surprise, and it is listened to by the food it foretold in this life, against the old self as a whole.
Honest name: an organ we give, as we are born with places in the brain where the senses meet.   Environment: PAIRS=1, SHEETS=16 (no newborn sheets), PACE0/PACE1 (how firmly it writes, how long it keeps), LOUDP (how loudly it is read)"""
import sys; from pathlib import Path; HERE = Path(__file__).parent; SRC = HERE / 'whole_gift'; OUT = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'pair_gift'); OUT.mkdir(exist_ok=True)
s = open(SRC / 'plain_5.py', encoding='utf-8', newline='').read()
def R(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
R("WHOLE = GB > 16 and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); G1 = GB + WHOLE", '''PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); NUM = dict(L=D + 1, P=A, A=2, S=W, E=W)
WHOLE = (GB > 16 or VP > 0) and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); GV = GB + VP; G1 = GV + WHOLE; PACE0, PACE1, LOUDP = (float(os.environ.get(k, v)) for k, v in (('PACE0', .5), ('PACE1', 3), ('LOUDP', 1)))
PC = [math.prod(NUM[c] for c in x) for x in PAT]; CUT = [sum(PC[:i]) for i in range(VP + 1)]; O1 = GB + G1 + G1 * A; WIDTH5 = O1 + (GV + (W + Q * CUT[-1] if VP else 0) if GV > 16 else 0)      # st[5]: old reckoning | food reckoning | foretellings | how much each voice was heard | the sound before | what lies on the patches
def patches(thing, place, rest, lamp, tone, before):
    """what every patch hears of one choice: thing (None: rest), place one-hot over three, rest 0/1 (M n 1), lamp (M n 1), the sound now, the sound before -> (M n cells)"""
    unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); f = dict(L=torch.cat([unit(thing), rest], -1), P=torch.cat([place, rest], -1), A=torch.cat([lamp, 1 - lamp], -1), S=unit(tone), E=unit(before)); out = []
    for x in PAT:
        u = f[x[0]]
        for c in x[1:]: u = (u[..., None] * f[c][..., None, :]).flatten(-2)
        out.append(u)
    return torch.cat(out, -1)
def each(S, u): return torch.stack([torch.einsum('mnqc,mn...c->mn...q', S[..., CUT[v]:CUT[v + 1]], u[..., CUT[v]:CUT[v + 1]]) for v in range(VP)], 2)      # what every patch answers by itself: M n V .. Q''')
R("if GB == 16 or 'bank.trust' not in sd: return sd", "if GV == 16 or 'bank.trust' not in sd: return sd")
R("    if n <= 0: return sd\n", '''    if VP and 'pair.pace' not in sd: sd['pair.pace'], sd['pair.trust'] = torch.tensor([[PACE0], [PACE1]]).expand(2, VP).clone(), t[1:].mean().expand(VP).clone()
    if n <= 0:
        if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3); sd['bank.trust'] = t
        return sd
''')
R("ln = p['bank.trust'][:, None, 1:]; s = p", "ln = p['bank.trust'][:, None, 1:]; ln = torch.cat([ln, p['pair.trust'][:, None]], 2) if VP else ln; s = p")
R("ln - s * Fe[..., :GB], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GB:]", "ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]")
R("torch.cat([z[..., :16] + z[..., GB:] * own, z[..., 16:GB]], 2).detach()", "torch.cat([z[..., :16] + z[..., GV:] * own, z[..., 16:GV]], 2).detach()")
R("def trusted(st): return st[5][..., -GB:] if GB > 16 else st[5][..., GB:2 * GB]", "def trusted(st): return st[5][..., O1:O1 + GV] if GV > 16 else st[5][..., GB:2 * GB]")
R("z(GB + G1 + G1 * A + GB * (GB > 16) if opts & FOOD else GB)", "z(WIDTH5 if opts & FOOD else GB)")
R("if g >= GB: return st\n", "if g >= GB and st[5].shape[-1] >= WIDTH5: return st\n"); R("torch.cat([o[..., :g], z(GB - g + G1 + G1 * A + GB)], 2)", "torch.cat([o[..., :g], z(WIDTH5 - g)], 2)")
# the beat
R("food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5];", "food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5]; all5_ = st[5];")
R("tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE", '''tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE''')
R("        qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, seen_, torch.stack(askb, 2) * 3 ** .5);", '''        if VP:
            assert food_; ech_, Sp_ = all5_[..., O1 + GV:O1 + GV + W], all5_[..., O1 + GV + W:].view(M, n, Q, CUT[-1]); tp_ = patches(felt[..., :D], e_, rested, lampw, tonew, ech_); lp_ = lambda j_, x_: (x_[..., None] + p['pair.pace'][:, None, j_]).repeat_interleave(torch.tensor(PC, device=x_.device), 2)[:, :, None]; ow_ = one_[..., None, None]
            sur_ = (post[:, :, None] - each(Sp_, tp_)).repeat_interleave(torch.tensor(PC, device=look.device), 2).transpose(2, 3); Sp_ = Sp_ * lp_(1, lg_[..., 1]).sigmoid() ** ow_ + 2 * (1 - (-lp_(0, lg_[..., 0])).sigmoid() ** ow_) * sur_ * tp_[:, :, None]
            zero_ = torch.zeros_like(rested); aq_ = torch.stack([patches(look[:, :, k_], eye_[k_].expand(M, n, K), zero_, lampl, sound, tonew) for k_ in range(K)] + [patches(torch.zeros_like(look[:, :, 0]), torch.zeros(M, n, K, device=DEV, dtype=look.dtype), zero_ + 1, lampl, sound, tonew)], 2); qp_ = each(Sp_, aq_) * 3 ** .5 * LOUDP
        qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_[..., :GB], seen_, torch.stack(askb, 2) * 3 ** .5); qb_ = qb_ + torch.einsum('mng,mngkq->mnkq', tr_[..., GB:], qp_) if VP else qb_;''')
R("qg_ = torch.cat([qg_, torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_;", "qg_ = torch.cat([qg_, *((qp_,) if VP else ()), torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_;")
R("*((tr_,) if GB > 16 else ())], 2)", "*((tr_,) if GV > 16 else ()), *((tonew, Sp_.flatten(2)) if VP else ())], 2)")
open(OUT / 'plain_5.py', 'w', encoding='utf-8', newline='').write(s); print('written', OUT / 'plain_5.py')
for f in ('engine.py', 'bank.cu', 'joint.cu', 'anyroom.py'): open(OUT / f, 'w', encoding='utf-8', newline='').write(open(SRC / f, encoding='utf-8', newline='').read())
