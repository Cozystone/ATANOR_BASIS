"""seat na, 12-30, second wall: the gift FOOD as ONE switch, made out of the files of fast9 as they stand now.
   python give_food.py [FOLDER]      writes FOLDER/plain_5.py engine.py bank.cu anyroom.py (default: food_gift beside this file).  Nothing in fast9 is touched; whoever wants it copies the four over.
The switch is the sign of the gifts (bit 31): OP_FOOD = 1901858568 - 2**31 = -245625080.  Off: every number as before.  On: how far a sheet of the joined memory is trusted is judged by how well it foretold in this life what was felt of the act taken (what the child would have expected had it listened to that sheet alone), not by how well it foresaw the child's whole thought.
A grown brain gets it by one number: bank.trust[0] = log(.3), the sharpness (learnt from there on)."""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC = HERE.parent / 'nursery' / 'fast9'; OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'food_gift'; OUT.mkdir(exist_ok=True)
def patch(name, *ab):
    s = open(SRC / name, encoding='utf-8', newline='').read(); assert 'FOOD' not in s, name + ' has the gift already'
    for a, b, *k in ab: k = k[0] if k else 1; assert s.count(a) == k, (name, a[:80], s.count(a)); s = s.replace(a, b)
    open(OUT / name, 'w', encoding='utf-8', newline='').write(s); print('written', OUT / name)
patch('plain_5.py',
 ("def lin(p, k, x):", "FOOD = 1 << 31      # gift: the SIGN of the gifts (12-30, found by na, tried by the seat of speech): a sheet of the joined bank is trusted by how well it foretold in this life what was felt of the act taken (what the infant would have expected, had it listened to that sheet alone), not by how well it foresaw the whole thought.  st[5] then holds: the old reckoning (GB), the food reckoning (GB), what each sheet foretells now of each act (GB x A)\ndef lin(p, k, x):"),
 ("Sb, Lr = st[4], st[5];", "food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5]; Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:].view(M, n, GB, A)) if food_ and Lr.shape[-1] > GB else (Lr[..., :GB], torch.zeros_like(Lr[..., :GB]), torch.zeros(M, n, GB, A, device=Lr.device, dtype=Lr.dtype));"),
 ("tr_ = (-p['bank.trust'][:, None, :1].exp() * Lr + p['bank.trust'][:, None, 1:]).softmax(2);", "Fe_ = (LAMB ** one_[..., None] * Fe_ + did * one_.clamp(max=1)[..., None] * ((Pd_ * felt[..., None, D + A:D + 2 * A]).sum(3) - felt[..., 16:17]) ** 2).detach() if food_ else Fe_; tr_ = (-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2);"),
 ("bank_ = (stay_, Lr, *((ctx_,) if opts & SCENE else ()));", "qg_ = torch.einsum('mngqc,mnkgc->mngkq', seen_, torch.stack(askb, 2) * 3 ** .5) if food_ else None; bank_ = [stay_, Lr, *((ctx_,) if opts & SCENE else ())];"),
 ("    if opts & 256: rd_ = torch.einsum('mnki,moi->mnko', q2, p['read2.weight']); rd_ = rd_ +", "    if opts & 256: rd_ = torch.einsum('mnki,moi->mnko', q2, p['read2.weight']); part_ = rd_; rd_ = rd_ +"),
 ("    t = torch.tanh(t) * (1 + torch.tanh(", "    if opts & BANK and food_: assert opts & BOTH and opts & 1024 and not opts & (1 | 4); alone_ = torch.tanh((t - rd_ + part_)[:, :, None] + torch.einsum('mngki,moi->mngko', qg_, p['bank.read'])); alone_ = torch.einsum('mngki,mi->mngk', alone_, p['thing.1.weight'][:, 1]) + p['thing.1.bias'][:, None, None, 1:2]      # what each sheet alone would make the infant expect of every place and of rest\n    t = torch.tanh(t) * (1 + torch.tanh("),
 ("o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, A, 2) + t;", "o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, A, 2)\n    if opts & BANK and food_: alone_ = torch.einsum('mnae,mnge->mnga', L0 + dv, alone_) if opts & LEAD else alone_; bank_[1] = torch.cat([bank_[1], Fe_, (alone_ + o[:, :, None, :, 1]).flatten(2)], 2)\n    o = o + t;"),
 ("*((z(GB, Q, CB), z(GB)) if opts & BANK else ())", "*((z(GB, Q, CB), z(GB * (2 + A) if opts & FOOD else GB)) if opts & BANK else ())"))
patch('bank.cu',
 ("LR[row * GB + g] = R; SL[l][g] = pr - sh * R;", "if (opts[m] >= 0) LR[row * GB + g] = R; SL[l][g] = pr - sh * LR[row * GB + g];      // births with the gift FOOD (below 0) bring their reckoning with them, as lived"))
patch('engine.py',
 ("LEAD = 536870912      # gift 536870912, in place of 1 and 8: where an act leads is learnt (lead.cu)", "LEAD = 536870912      # gift 536870912, in place of 1 and 8: where an act leads is learnt (lead.cu)\nFOOD = 1 << 31      # gift: the sign of the gifts (12-30): see plain_5.py.  The push takes each sheet's reckoning as it was lived: FT (M T n 16), st[5][..., 16:32] after every look; life.cu does not know this gift"),
 ("def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, opts, clip=.2, con=None, cnt=None):", "def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, opts, clip=.2, con=None, cnt=None, FT=None):"),
 ("    EL, EW = EL.contiguous(), EW.contiguous()\n", "    EL, EW = EL.contiguous(), EW.contiguous(); assert FT is not None or not bool((opts < 0).any()), 'births with the gift FOOD must bring FT'\n"),
 ("qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB);", "qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB) if FT is None else FT.reshape(M, N, GB).float().contiguous().clone();"),
 ("    M = len(th); N = len(kinds); n = N // M; e = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=DEV); w = pack(", "    assert opts is None or not bool((opts < 0).any()), 'life.cu does not know the gift FOOD'; M = len(th); N = len(kinds); n = N // M; e = lambda *s, t=torch.float32: torch.empty(*s, dtype=t, device=DEV); w = pack("),
 ("for (X, a, LP, V, R, mk, _, hand, DT, FE), gam in zip(Zs, gams):", "for (X, a, LP, V, R, mk, _, hand, DT, FE, *FT), gam in zip(Zs, gams):"),
 ("K_.append((X, a, LP, torch.cat(AD, 2), torch.cat(RT, 2), FE, mk, hand, last, EL, EW));", "K_.append((X, a, LP, torch.cat(AD, 2), torch.cat(RT, 2), FE, mk, hand, last, EL, EW, *FT));"),
 ("d = d + push(th, *[x.index_select(2, h) for x in k], opts, clip=clip, cnt=c)", "k_ = [x.index_select(2, h) for x in k]; d = d + push(th, *k_[:11], opts, clip=clip, cnt=c, FT=k_[11] if len(k_) > 11 else None)"),
 ("X, a, LP, V, R, mk, _, hand, DT, FE = Z; M, T, n = a.shape; last =", "X, a, LP, V, R, mk, _, hand, DT, FE, *FT = Z; ft = lambda q: FT[0].index_select(2, q) if FT else None; M, T, n = a.shape; last ="),
 ("for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con), lr); continue", "for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con, FT=ft(q)), lr); continue"),
 ("for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con, cnt=c) for h in q.chunk(cuts)), lr)", "for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)], opts, clip=clip, con=con, cnt=c, FT=ft(h)) for h in q.chunk(cuts)), lr)"))
patch('anyroom.py',
 ("Z = [[] for _ in range(7)];", "Z = [[] for _ in range(7)]; FT = [];"),
 ("        if rec: X = torch.cat(", "        if rec and op & J.FOOD: FT.append(st[5][..., J.GB:2 * J.GB].float())\n        if rec: X = torch.cat("),
 ("torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6), torch.ones_like(RW), FE)", "torch.full_like(a, 0 | 1 << 2 | 2 << 4 | 3 << 6), torch.ones_like(RW), FE, *((torch.stack(FT, 1).contiguous(),) if FT else ()))"),
 ("assert OP > 1e6 and", "assert abs(OP) > 1e6 and"))
