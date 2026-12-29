"""pair_one -> pair_three (12-30 06:30, seat na).   python give_three.py      (from na_check)
   1 voices of three: a patch may be folded.  LPS~64 : the product of look, place and sound (288 cells) laid by lot, with signs drawn by lot, onto 64 cells (a sketch: how alike two scenes are is kept to about one part in eight).  Without a brain (whole2_np.py): rooms where three clues count .33 -> .70-.87 in looks 33-64 with 64 cells each, rooms of two unharmed; one single voice for the whole scene does not do it (.37), for no scene comes twice
   2 MET=1: what was foretold is asked of the place the hand MET, not of the one it meant (found by the seat of memory, 12-30 06:14: a hand that slips was taken for a room that had changed).  What every voice foretells is kept for the places, before it is known where an act leads, and what the core alone adds for the act beside it: so rooms with crossed hands stay right too
   3 AWAKE=1: a voice that has nothing to say (no sound, not called) is not heard, and is not blamed for that look: it is charged what all together missed (asked for by the seat of speech, 06:20; experts that sleep: Freund, Schapire, Singer & Warmuth 1997, not looked up again)"""
import os, shutil; os.makedirs('pair_three', exist_ok=True)
for f in os.listdir('pair_one'): shutil.copy(f'pair_one/{f}', f'pair_three/{f}') if os.path.isfile(f'pair_one/{f}') else None
s = open('pair_one/plain_5.py', encoding='utf-8').read()
def R(a, b, k=1):
    global s; assert s.count(a) == k, (a[:100], s.count(a)); s = s.replace(a, b)
HEAD_ = "MET, AWAKE = int(os.environ.get('MET', 1)), int(os.environ.get('AWAKE', 0)); END = 8 if MET else 4; NC = lambda x: int(x.split('~')[1]) if '~' in x else math.prod(NUM[c] for c in x); PC = [NC(x) for x in PAT]; CUT"
R("PC = [math.prod(NUM[c] for c in x) for x in PAT]; CUT", HEAD_); R("+ NW + 4 if VP else 0) if GV > 16 else 0)", "+ NW + END if VP else 0) if GV > 16 else 0)")
R("""    for x in PAT:
        u = f[x[0]]
        for c in x[1:]: u = (u[..., None] * f[c][..., None, :]).flatten(-2)
        out.append(u)""", """    for y in PAT:
        x, _, w_ = y.partition('~'); u = f[x[0]]
        for c in x[1:]: u = (u[..., None] * f[c][..., None, :]).flatten(-2)
        out.append(fold(y, u) if w_ else u)""")
R("def patches(thing,", """FOLDS = {}
def fold(y, u):      # a product of senses laid onto few cells: every one of its cells goes to a cell drawn by lot with a sign drawn by lot (always the same lots); as long afterwards as before
    if y not in FOLDS: x, _, w_ = y.partition('~'); tot = math.prod(NUM[c] for c in x); q = torch.Generator().manual_seed(sum(ord(c) * 31 ** i for i, c in enumerate(y))); F_ = torch.zeros(tot, int(w_)); F_[torch.arange(tot), torch.randint(0, int(w_), (tot,), generator=q)] = torch.randint(0, 2, (tot,), generator=q).float() * 2 - 1; FOLDS[y] = F_.to(DEV)
    v = u @ FOLDS[y].to(u.dtype); return v * ((u.square().sum(-1, keepdim=True) + 1e-9) / (v.square().sum(-1, keepdim=True) + 1e-9)).sqrt()
def lit(tone, before, now, called):      # how much every voice has to say at this look (M n GV): a sheet always, a patch only if all it listens to is there
    q = lambda x: x.square().sum(-1, keepdim=True) / (x.square().sum(-1, keepdim=True) + .01); one = torch.ones_like(tone[..., :1]); l = dict(L=one, P=one, A=one, S=q(tone), E=q(before), N=q(now), C=called ** 2 if called is not None else one); return torch.cat([one.expand(*one.shape[:-1], GB), *(math.prod((l[c] for c in y.partition('~')[0]), start=one) for y in PAT)], -1)
def patches(thing,""")
R("    E = ((belief(p, Fe)[..., None] * Pd).sum(2) * felt[..., D + A:D + 2 * A]).sum(2, keepdim=True);", "    b_ = belief(p, Fe) * aw; E = (b_ * Pd).sum(2, keepdim=True) / b_.sum(2, keepdim=True);"); R("def let_go(p, Fe, Pd, felt, did, late):", "def let_go(p, Fe, Pd, felt, did, late, aw=1.):")
R("        leave_, late_ = let_go(p, Fe_, Pd_, felt, did, all5_[..., -4:-1]) if", """        Fo_ = ((Pd_ * felt[..., None, D:D + A]).sum(3) + (all5_[..., -8:-4] * felt[..., D + A:D + 2 * A]).sum(2, keepdim=True) if MET and VP else (Pd_ * felt[..., None, D + A:D + 2 * A]).sum(3)) if food_ else None      # what every voice had foretold of what then came
        if VP and food_ and AWAKE:      # which voices had something to say of what was touched; the old self (last place) always
            un0_ = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); cw0_ = (un0_(torch.einsum('mnwc,mnc->mnw', all5_[..., -END - NW:-END].view(M, n, W, -1)[..., :D * D], two(felt[..., :D]) * (1 - rested) * did)) * un0_(tonew)).sum(-1, keepdim=True).clamp(min=0) if NAMES else None; aw_ = lit(tonew, all5_[..., O1 + GV:O1 + GV + W], sound, cw0_); aw_ = torch.cat([aw_, *((torch.ones_like(one_[..., None]),) if WHOLE else ())], 2); b0_ = belief(p, Fe_) * aw_; mix_ = ((b0_ * Fo_).sum(2, keepdim=True) / b0_.sum(2, keepdim=True) - felt[..., 16:17]) ** 2
        else: aw_ = 1.
        leave_, late_ = let_go(p, Fe_, Fo_, felt, did, all5_[..., -4:-1], aw_) if""")
R("((Pd_ * felt[..., None, D + A:D + 2 * A]).sum(3) - felt[..., 16:17]) ** 2)", "(((Fo_ - felt[..., 16:17]) ** 2) * aw_ + (1 - aw_) * mix_ if VP and AWAKE else (Fo_ - felt[..., 16:17]) ** 2))")
R("all5_[..., -4 - NW:-4]", "all5_[..., -END - NW:-END]"); R("st[5][..., -4 - NW:-4]", "st[5][..., -END - NW:-END]")
R("alone_ = torch.einsum('mnae,mnge->mnga', L0 + dv, alone_) if opts & LEAD else alone_;", "alone_ = torch.einsum('mnae,mnge->mnga', L0 + dv, alone_) if opts & LEAD and not (MET and VP) else alone_;"); R("(alone_ + o[:, :, None, :, 1]).flatten(2)", "(alone_ if MET and VP else alone_ + o[:, :, None, :, 1]).flatten(2)"); R("*((Sn_.flatten(2),) if NAMES else ()), late_,", "*((Sn_.flatten(2),) if NAMES else ()), *((o[..., 1],) if MET else ()), late_,")
R("        qb_ = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_[..., :GB], seen_, torch.stack(askb, 2) * 3 ** .5); qb_ = qb_ + torch.einsum('mng,mngkq->mnkq', tr_[..., GB:], qp_) if VP else qb_;", """        if VP and AWAKE: wk_ = tr_[:, :, None] * torch.stack([lit(sound, tonew, sound, call_[k_]) for k_ in range(K + 1)], 2); wk_ = wk_ / wk_.sum(3, keepdim=True).clamp(min=1e-6)      # M n choice voice: only those that have something to say of this choice share the hearing
        else: wk_ = tr_[:, :, None].expand(M, n, K + 1, tr_.shape[-1])
        qb_ = torch.einsum('mnkg,mngqc,mnkgc->mnkq', wk_[..., :GB], seen_, torch.stack(askb, 2) * 3 ** .5); qb_ = qb_ + torch.einsum('mnkg,mngkq->mnkq', wk_[..., GB:], qp_) if VP else qb_;""")
open('pair_three/plain_5.py', 'w', encoding='utf-8').write(s)
e = open('pair_one/engine.py', encoding='utf-8').read()
for a, b in (("PC = [math.prod(NUM[c] for c in x) for x in PAT]; CUT", HEAD_), ("+ NW + 4 if VP else 0) if GV > 16 else 0)", "+ NW + END if VP else 0) if GV > 16 else 0)")): assert e.count(a) == 1, a[:60]; e = e.replace(a, b)
open('pair_three/engine.py', 'w', encoding='utf-8').write(e); print('written; the push does not know folded patches nor sleeping voices yet')
