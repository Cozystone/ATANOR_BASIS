"""The judge for brains reared in the fast nursery (12-25 00:13). Nothing here comes from the fast code: the old rooms (infant2, nursery, rooms4, roomsK, broad), and the net written out once more, slowly, one beat at a time, in plain torch.
   python fast/plain.py ROOMS N SHEET OPTS FILE [FILE ..]        OPTS: the sum of 1 hand map, 2 afterimage, 4 gain    (exam form; right / wiped / gap as in flock.gap; room G also where the mean feeling misleads)
   python fast/plain.py check                                     against the fast nursery: chances, worth and every push"""
import os, sys
from pathlib import Path
HERE = Path(__file__).parent; sys.path[:0] = [str(HERE.parent), str(HERE)]; os.chdir(HERE.parent); _argv, sys.argv = sys.argv, sys.argv[:1] + ['-']
import torch, json
import flock as F, broad as Bd, infant2 as I, rooms4, roomsK
sys.argv = _argv
from infant2 import DEV, K, D, A, W, L
FIRM = float(os.environ.get('FIRM', 4.3)); H, Q, P = 176, 12, 24; F.FLOOR['A'] = .61
TASTE = 4194304      # gift 4194304: what is felt of an act is what it did to the body, not how much better off the infant is for it (the worlds give it as w.taste)
MEND = 134217728      # gift 134217728: how badly a sheet foresaw is counted by the share of the error this look mended
MIND = 33554432      # gift 33554432: every sheet of the bank has a sixth ear, which hears the core's own thought at that look
SCENE = 2097152      # gift 2097152: the bank's fifth ear hears what had been felt when the scene in view came up, and keeps it as long as that scene stays
BOTH = 1073741824      # gift 1073741824: the joined bank does not take the place of the second sheet; both are heard, each through wires of its own
LEAD = 536870912      # gift 536870912, in place of the notebook of the hands (1) and its doubt (8): where an act leads is itself learnt: what to expect at the start of a life, how far one try moves it and how fast it slides back are all numbers of the brain
GB = int(os.environ.get('SHEETS') or 16); BANK, CB, PB, LAMB = 268435456, 12, GB * 12, .98      # gift 268435456: the second memory is a joined bank, sixteen sheets of twelve cells; every sheet has an ear for each of five senses (look, place, lamp, sound, what had just been felt), open or nearly shut, and a cell answers to all it hears at once (a product); its own pace of forgetting; how badly each foresaw is remembered (fading by .98 a second) and those that foresaw best are listened to most.  Nothing of that memory is told to the core
FOOD = 1 << 31      # gift: the SIGN of the gifts (12-30, found by na, tried by the seat of speech): a sheet of the joined bank is trusted by how well it foretold in this life what was felt of the act taken (what the infant would have expected, had it listened to that sheet alone), not by how well it foresaw the whole thought.  st[5] then holds: the old reckoning (GB), the food reckoning (GB), what each sheet foretells now of each act (GB x A)
def lin(p, k, x): b = p.get(k + '.bias'); y = torch.einsum('mni,moi->mno', x, p[k + '.weight']); return y if b is None else y + b[:, None]
def lawful(g, kk, e): a = 2 * g * kk; u = (1 - a).clamp(min=.05); return (1 - u ** e + (a - .95).relu() * e * u.detach() ** (e - 1)) / kk      # gift 65536: a second leaves the same trace however often it is looked at
def beat(p, look, store, lamp, sound, felt, st, opts, el=None):
    """one look of M infants, n lives each.  st: core, sheet, last scene, where each act led last.  el (M n): seconds gone by since the look before; births with gift 2048 keep, fade and write by it (gate to the power of the seconds), 4096: write as firmly however short"""
    timed = el is not None and bool(opts & 2048); ec = es = ew = el
    M, n = look.shape[:2]; h, SS_, last, led = st[:4]; S, S2 = SS_[:, :, :Q], SS_[:, :, Q:]; x = torch.cat([look.flatten(2), sound, store[..., None], lamp[..., None], felt], 2)
    key = torch.einsum('mnki,moi->mnko', look, p['look.weight']); lampl = lamp[..., None].to(look.dtype)
    if opts & 64: u = torch.cat([look.sum(2, keepdim=True) - look, torch.eye(K, device=DEV, dtype=look.dtype).expand(M, n, K, K), lampl[:, :, None].expand(M, n, K, 1), sound[:, :, None].expand(M, n, K, W)], 3); key = torch.tanh(key + torch.einsum('mnki,moi->mnko', u, p['wide.weight']))      # the question about a thing hears its setting
    wi, wh = p['cell.weight_ih_l0'], p['cell.weight_hh_l0']; a = torch.einsum('mni,moi->mno', x, wi) + p['cell.bias_ih_l0'][:, None]; b = torch.einsum('mni,moi->mno', h, wh) + p['cell.bias_hh_l0'][:, None]
    if opts & 32: a = a + torch.einsum('mni,moi->mno', torch.einsum('mnqp,mnp->mnq', S, torch.einsum('mni,moi->mno', st[0], p['ask.weight'])), p['back.weight'][:, :, K * Q:])      # what the memory answers to a question of the core's own, put a beat ago
    if opts & 16: a = a + torch.einsum('mni,moi->mno', torch.einsum('mnqp,mnkp->mnkq', S, key).flatten(2), p['back.weight'][:, :, :K * Q])      # what the memory answers for the things in view, heard by the core before it thinks
    if timed and opts & 32768: ec, es, ew = (el[..., None] + (1 - el[..., None]).relu() * lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid() * torch.tensor([1., 0. if opts & 131072 else 1., 1.], device=x.device, dtype=x.dtype)).unbind(2)      # gift 32768: how much of a whole step this look counts for: for the core, for what the sheets keep (with gift 131072 always just its seconds), for what is written
    r, z = (a[..., :H] + b[..., :H]).sigmoid(), (a[..., H:2 * H] + b[..., H:2 * H]).sigmoid(); z1 = z; z = z ** (ec[..., None] + ((1 - ec[..., None]).relu() * (1 - z) ** 2 if opts & 262144 else 0.)) if timed else z; c_ = torch.tanh(a[..., 2 * H:] + r * b[..., 2 * H:]); hm = (1 - z) * c_ + z * h; gl = timed and bool(opts & 524288); z = z1 ** (ec[..., None] + (1 - ec[..., None]).relu() * (1 - z1) ** 2) if gl and opts & 8388608 else z1 ** ec[..., None].clamp(min=1) if gl and not opts & 1048576 else z; h = (1 - z) * c_ + z * h      # hm: what stays; h: what is thought (gift 524288: made of a whole second of what is seen, however short the look; otherwise the same)
    pre = lin(p, 'pre', torch.cat([h, x], 2))
    if opts & 2: pre = pre + torch.einsum('mni,moi->mno', last[..., :K * D], p['after.weight'])
    if opts & 128:      # stamped under the question that would be asked about what was touched, in the setting where it stood
        pre = pre + torch.einsum('mni,moi->mno', felt[..., :D], p['look.weight']); e_ = felt[..., D:D + K]; on = e_.sum(2, keepdim=True); l_ = last[..., :K * D].view(M, n, K, D)
        if opts & 64: pre = pre + torch.einsum('mni,moi->mno', torch.cat([(l_ * (1 - e_)[..., None]).sum(2) * on, e_, last[..., K * D:K * D + 1 + W] * on], 2), p['wide.weight'])
    raw = pre; pre = torch.tanh(pre) / P ** .5; g, keep = lin(p, 'gate', h).sigmoid().unbind(2); keep1 = keep ** es.clamp(min=1) if gl else keep; keep = keep ** es if timed else keep; g1_ = g; g = 1 - (1 - g) ** ew if timed and not opts & 4096 else g; post = torch.tanh(lin(p, 'post', h)); firm = lambda k_: g / ((k_ * k_).sum(2) + .02) if opts & 16384 else 2 * g if not (timed and opts & 65536 and not opts & 4096) else lawful(g1_, (k_ * k_).sum(2).clamp(min=1e-8), ew);      # gift 16384: one look can write the whole of it
    whole1 = None if not gl else 2 * g1_ if opts & 4096 else 2 * (1 - (1 - g1_) ** ew.clamp(min=1)); err = post - torch.einsum('mnqp,mnp->mnq', S, pre); Sm = S * keep[..., None, None] + firm(pre)[..., None, None] * err[..., None] * pre[..., None, :]; S = S * keep1[..., None, None] + whole1[..., None, None] * err[..., None] * pre[..., None, :] if gl else Sm; q = torch.einsum('mnqp,mnkp->mnkq', S, key)
    if opts & 256:      # the second sheet: what happened, stamped and asked in its setting; with 512 that setting holds what had just been felt, with 1024 a rest is an episode too
        e_ = felt[..., D:D + K]; on = e_.sum(2, keepdim=True); l_ = last[..., :K * D].view(M, n, K, D); la_, fe_ = last[..., K * D:K * D + 1 + W], last[..., K * D + 1 + W:K * D + 1 + W + 17]; ein = lambda x, w_: torch.einsum('mni,moi->mno', x, w_); v_ = p['wide.weight']; rested = felt[..., D + K:D + K + 1] if opts & 1024 else 0. * on
        did = on + rested; env_ = torch.cat([(l_ * (1 - e_)[..., None]).sum(2) * did, e_, la_ * did], 2); p2 = ein(felt[..., :D], p['eye2.weight']) + rested * p['rest.key'][:, None]; p2 = p2 * (1 + ein(torch.cat([env_, fe_ * did], 2), p['bind.weight'])) if opts & 8192 else p2; p2 = p2 + ein(env_, v_) + (ein(fe_ * did, p['past.weight']) if opts & 512 and not opts & BANK else 0.); p2 = torch.tanh(p2) / P ** .5
        e2_ = (post - torch.einsum('mnqp,mnp->mnq', S2, p2))[..., None] * p2[..., None, :]; k2_, f2_, k3_, f3_ = keep, firm(p2), keep1, whole1
        if opts & 67108864: assert not opts & (16384 | 65536 | 32768 | 4096); g2_, k3_ = lin(p, 'gate2', h).sigmoid().unbind(2); f3_ = 2 * (1 - (1 - g2_) ** ew.clamp(min=1)) if gl else None; k2_, k3_ = k3_ ** es if timed else k3_, k3_ ** es.clamp(min=1) if gl else k3_; f2_ = 2 * (1 - (1 - g2_) ** ew if timed else g2_)      # gates of its own
        S2m = S2 * k2_[..., None, None] + f2_[..., None, None] * e2_; S2 = S2 * k3_[..., None, None] + f3_[..., None, None] * e2_ if gl else S2m; now_ = ein(felt, p['past.weight']) if opts & 512 and not opts & BANK else 0. * p2; lamps = torch.cat([lampl, sound], 2); ask_ = []
        turn_ = lambda key_, set_: key_ * (1 + ein(torch.cat([set_, felt.to(look.dtype)], 2), p['bind.weight'])) if opts & 8192 else key_      # gift 8192: the setting and what was just felt turn the key
        for k_ in range(K): set_ = torch.cat([look.sum(2) - look[:, :, k_], torch.eye(K, device=DEV, dtype=look.dtype)[k_].expand(M, n, K), lamps], 2); ask_.append(torch.tanh(turn_(ein(look[:, :, k_], p['eye2.weight']), set_) + ein(set_, v_) + now_))
        if opts & 1024: set_ = torch.cat([look.sum(2), torch.zeros(M, n, K, device=DEV, dtype=look.dtype), lamps], 2); ask_.append(torch.tanh(turn_(p['rest.key'][:, None].expand(M, n, P), set_) + ein(set_, v_) + now_))
        q2 = torch.einsum('mnqp,mnkp->mnkq', S2, torch.stack(ask_, 2))
    if opts & BANK:      # the joined bank (12-25 14:40): sixteen sheets; a cell of a sheet speaks for several senses at once (their answers are multiplied, not added), every sheet with an ear of its own for each sense, open or nearly shut; the key is brought to length one
        assert opts & 256 and not opts & (16384 | 65536 | 32768 | 4096 | 8192 | 67108864); food_ = bool(opts & FOOD); Sb, Lr = st[4], st[5]; all5_ = torch.nn.functional.pad(st[5], (0, WIDTH5 - st[5].shape[-1])) if VP and food_ and st[5].shape[-1] == GB else st[5]; Lr = all5_; Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:GB + G1], Lr[..., GB + G1:GB + G1 + G1 * A].view(M, n, G1, A)) if food_ and Lr.shape[-1] > GB else (Lr[..., :GB], torch.zeros(M, n, G1, device=Lr.device, dtype=Lr.dtype), torch.zeros(M, n, G1, A, device=Lr.device, dtype=Lr.dtype)); ctx_ = torch.where(((look.flatten(2) != last[..., :K * D]).any(2) | (lampl[..., 0] != last[..., K * D]))[..., None], felt.to(look.dtype), st[6]) if opts & SCENE else felt; fe_ = st[6] if opts & SCENE else fe_; one_ = torch.ones_like(store) if not timed else el; lg_ = lin(p, 'gate', h); lw_, lk_ = lg_[..., 0:1] + p['bank.pace'][:, None, 0], lg_[..., 1:2] + p['bank.pace'][:, None, 1]; open_ = p['bank.ear'].sigmoid()[..., None].expand(M, 5, GB, CB).reshape(M, 5, 1, PB)
        def joined(thing, near_, place, lamp_, tone, before_, mind_):      # thing: its look (None: rest); near_: the looks of the others together; place: one-hot (None: rest); before_: what had just been felt when it was reached
            f_ = [torch.tanh((ein(thing, p['bank.look']) if thing is not None else p['bank.rest'][:, None]) + ein(near_, p['bank.near'])), torch.tanh(ein(place, p['bank.place'])) if place is not None else torch.ones(M, n, PB, device=DEV, dtype=look.dtype), torch.tanh(ein(torch.cat([lamp_, 1 - lamp_], 2), p['bank.lamp'])), torch.tanh(ein(tone, p['bank.sound'])), torch.tanh(ein(before_, p['bank.past'])) if opts & 512 else torch.ones(M, n, PB, device=DEV, dtype=look.dtype)]
            u_ = 1.
            for j_ in range(5): u_ = u_ * (1 + open_[:, j_] * (f_[j_] - 1))
            if 'bank.two' in p: u_ = u_ * (1 + p['bank.two'].sigmoid()[..., None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(thing, p['bank.look2']) if thing is not None else p['bank.rest2'][:, None]) - 1))      # a second foot on the look
            if opts & MIND: u_ = u_ * (1 + p['bank.mear'].sigmoid()[..., None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(mind_, p['bank.mind'])) - 1))
            u_ = u_.view(M, n, GB, CB); return u_ / ((u_ ** 2).sum(3, keepdim=True) + 1e-4).sqrt()
        was_ = l_.sum(2); lampw, tonew = la_[..., :1], la_[..., 1:]; touch_ = joined(felt[..., :D], was_ - (l_ * e_[..., None]).sum(2), e_, lampw, tonew, fe_, st[0]); still_ = joined(None, was_, None, lampw, tonew, fe_, st[0]); pb = touch_ * on[..., None] + still_ * rested[..., None]
        raw_ = post[:, :, None] - torch.einsum('mngqc,mngc->mngq', Sb, pb); up_ = raw_[..., None] * pb[..., None, :]; ex = lambda x_: x_[..., None, None]
        stay_ = Sb * ex(lk_.sigmoid() ** one_[..., None]) + ex(2 * (1 - (-lw_).sigmoid() ** one_[..., None])) * up_; o1_ = one_.clamp(min=1)[..., None]; seen_ = Sb * ex(lk_.sigmoid() ** o1_) + ex(2 * (1 - (-lw_).sigmoid() ** o1_)) * up_ if gl else stay_
        Fo_ = ((Pd_ * felt[..., None, D:D + A]).sum(3) + (all5_[..., -8:-4] * felt[..., D + A:D + 2 * A]).sum(2, keepdim=True) if MET and VP else (Pd_ * felt[..., None, D + A:D + 2 * A]).sum(3)) if food_ else None      # what every voice had foretold of what then came
        if VP and food_ and AWAKE:      # which voices had something to say of what was touched; the old self (last place) always
            un0_ = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); cw0_ = (un0_(torch.einsum('mnwc,mnc->mnw', all5_[..., -END - NW:-END].view(M, n, W, -1)[..., :D * D], two(felt[..., :D]) * (1 - rested) * did)) * un0_(tonew)).sum(-1, keepdim=True).clamp(min=0) if NAMES else None; aw_ = lit(tonew, all5_[..., O1 + GV:O1 + GV + W], sound, cw0_); aw_ = torch.cat([aw_, *((torch.ones_like(one_[..., None]),) if WHOLE else ())], 2); b0_ = belief(p, Fe_) * aw_; mix_ = ((b0_ * Fo_).sum(2, keepdim=True) / b0_.sum(2, keepdim=True) - felt[..., 16:17]) ** 2
        else: aw_ = 1.
        leave_, late_ = let_go(p, Fe_, Fo_, felt, did, all5_[..., -4:-1], aw_) if VP and food_ and (LETGO or LETNUM or 'pair.let' in p) else (None, all5_[..., -4:-1])
        Lr = (LAMB ** one_[..., None] * Lr + did * (mended(1 - 2 * (1 - (-lw_).sigmoid() ** one_[..., None]), one_[..., None]) if opts & MEND else one_.clamp(max=1)[..., None]) * (raw_ ** 2).mean(3)).detach(); Fe_ = (LAMB ** one_[..., None] * Fe_ + did * one_.clamp(max=1)[..., None] * (((Fo_ - felt[..., 16:17]) ** 2) * aw_ + (1 - aw_) * mix_ if VP and AWAKE else (Fo_ - felt[..., 16:17]) ** 2)).detach() if food_ else Fe_; Fe_ = Fe_ * leave_ if leave_ is not None else Fe_; tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE else ((-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2), None); eye_ = torch.eye(K, device=DEV, dtype=look.dtype)
        askb = [joined(look[:, :, k_], look.sum(2) - look[:, :, k_], eye_[k_].expand(M, n, K), lampl, sound, ctx_, h) for k_ in range(K)] + ([joined(None, look.sum(2), None, lampl, sound, ctx_, h)] if opts & 1024 else [])
        if VP:
            if NAMES:      # what a thing is called: the sound that came with its touch, laid over its look by surprise; only when a thing was touched and there was a sound.  C: how well a thing's own sound goes with what is heard now (1: it is being called)
                Sn_ = all5_[..., -END - NW:-END].view(M, n, W, -1).clone(); un_ = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); k2_ = two(felt[..., :D]) * (1 - rested) * did; had_ = torch.einsum('mnwc,mnc->mnw', Sn_[..., :D * D], k2_); cw_ = (un_(had_) * un_(tonew)).sum(-1, keepdim=True).clamp(min=0); Sn_ = Sn_ * KEEPN; Sn_[..., :D * D] = Sn_[..., :D * D] + (un_(sound) - had_)[..., None] * k2_[..., None, :] * (sound.square().sum(-1) > 0).to(sound.dtype)[..., None, None]; call_ = [(un_(torch.einsum('mnwc,mnc->mnw', Sn_[..., :D * D], two(look[:, :, k_]))) * un_(sound)).sum(-1, keepdim=True).clamp(min=0) for k_ in range(K)] + [torch.zeros_like(cw_)]
            else: cw_, call_ = None, [None] * (K + 1)
            assert food_; ech_, Sp_ = all5_[..., O1 + GV:O1 + GV + W], all5_[..., O1 + GV + W:O1 + GV + W + Q * CUT[-1]].view(M, n, Q, CUT[-1]); tp_ = patches(felt[..., :D], e_, rested, lampw, tonew, ech_, sound, cw_); lp_ = lambda j_, x_: (x_[..., None] + p['pair.pace'][:, None, j_]).repeat_interleave(torch.tensor(PC, device=x_.device), 2)[:, :, None]; ow_ = one_[..., None, None]
            Sp_ = Sp_ * leave_[..., None] if leave_ is not None else Sp_
            sur_ = (post[:, :, None] - each(Sp_, tp_)).repeat_interleave(torch.tensor(PC, device=look.device), 2).transpose(2, 3); Sp_ = Sp_ * lp_(1, lg_[..., 1]).sigmoid() ** ow_ + 2 * (1 - (-lp_(0, lg_[..., 0])).sigmoid() ** ow_) * sur_ * tp_[:, :, None]
            zero_ = torch.zeros_like(rested); aq_ = torch.stack([patches(look[:, :, k_], eye_[k_].expand(M, n, K), zero_, lampl, sound, tonew, sound, call_[k_]) for k_ in range(K)] + [patches(torch.zeros_like(look[:, :, 0]), torch.zeros(M, n, K, device=DEV, dtype=look.dtype), zero_ + 1, lampl, sound, tonew, sound, call_[K])], 2); qp_ = each(Sp_, aq_) * 3 ** .5 * LOUDP
        if VP and AWAKE: wk_ = tr_[:, :, None] * torch.stack([lit(sound, tonew, sound, call_[k_]) for k_ in range(K + 1)], 2); wk_ = wk_ / wk_.sum(3, keepdim=True).clamp(min=1e-6)      # M n choice voice: only those that have something to say of this choice share the hearing
        else: wk_ = tr_[:, :, None].expand(M, n, K + 1, tr_.shape[-1])
        qb_ = torch.einsum('mnkg,mngqc,mnkgc->mnkq', wk_[..., :GB], seen_, torch.stack(askb, 2) * 3 ** .5); qb_ = qb_ + torch.einsum('mnkg,mngkq->mnkq', wk_[..., GB:], qp_) if VP else qb_; qg_ = torch.einsum('mngqc,mnkgc->mngkq', seen_, torch.stack(askb, 2) * 3 ** .5) if food_ else None; qg_ = torch.cat([qg_, *((qp_,) if VP else ()), torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_; bank_ = [stay_, Lr, *((ctx_,) if opts & SCENE else ())]; q2 = q2 if opts & BOTH else qb_
    head_ = lin(p, 'ctx', torch.cat([h, sound], 2))[:, :, None] + p['see.bias'][:, None, None]; t = torch.einsum('mnki,moi->mnko', look, p['see.weight']) + p['where'][:, None] + head_ + torch.einsum('mnki,moi->mnko', q, p['read.weight'])
    if opts & 256: rd_ = torch.einsum('mnki,moi->mnko', q2, p['read2.weight']); part_ = rd_; rd_ = rd_ + torch.einsum('mnki,moi->mnko', qb_, p['bank.read']) if opts & BOTH and opts & BANK else rd_; t = t + rd_[:, :, :K]
    if opts & 256 and opts & 1024: t = torch.cat([t, head_ + p['rest.where'][:, None, None] + rd_[:, :, K:]], 2)
    if opts & BANK and food_: assert opts & BOTH and opts & 1024 and not opts & (1 | 4); alone_ = torch.tanh((t - rd_ + part_)[:, :, None] + torch.einsum('mngki,moi->mngko', qg_, p['bank.read'])); alone_ = torch.einsum('mngki,mi->mngk', alone_, p['thing.1.weight'][:, 1]) + p['thing.1.bias'][:, None, None, 1:2]      # what each sheet alone would make the infant expect of every place and of rest
    t = torch.tanh(t) * (1 + torch.tanh(torch.einsum('mni,moi->mno', h, p['gain.weight'])))[:, :, None] if opts & 4 else torch.tanh(t); t = torch.einsum('mnki,moi->mnko', t, p['thing.1.weight']) + p['thing.1.bias'][:, None, None]; t = t if t.shape[2] == A else torch.cat([t, torch.zeros_like(t[:, :, :1])], 2)
    if opts & 1: t = torch.einsum('mnae,mneo->mnao', led, t)
    lead_ = ()
    if opts & LEAD:
        assert not opts & 1; L0 = p['hand.prior'].view(M, 1, A, A); L0 = L0.softmax(3) if opts & 8 else L0; dv = st[-1] * (p['hand.pace'][:, 1].sigmoid()[:, None] ** (torch.ones_like(store) if not timed else el))[..., None, None]; act_, end_ = felt[..., D + A:D + 2 * A, None], felt[..., None, D:D + A]
        rate_ = p['hand.pace'][:, 0].sigmoid().view(M, 1, 1, 1)
        if DOUBT: did_, had_h, row_h = act_.sum((2, 3)), (st[-1] * act_).sum(2), ((L0 + st[-1]) * act_).sum(2); s_ = ((had_h.amax(-1) - (had_h * end_[:, :, 0]).sum(-1).clamp(min=0)).clamp(0, 1) * did_).detach(); off_ = ((row_h.amax(-1) - (row_h * end_[:, :, 0]).sum(-1)).clamp(0, 1) * did_).detach(); dv = dv * (1 - s_)[..., None, None]; rate_ = rate_ + (1 - rate_) * off_[..., None, None]      # the hand that doubts itself (12-30, give_doubt.py)
        dv = dv + rate_ * act_ * (end_ - L0 - dv); lead_ = (dv,); t = torch.einsum('mnae,mneo->mnao', L0 + dv, t)
    o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, A, 2)
    if opts & BANK and food_: alone_ = torch.einsum('mnae,mnge->mnga', L0 + dv, alone_) if opts & LEAD and not (MET and VP) else alone_; bank_[1] = torch.cat([bank_[1], Fe_, (alone_ if MET and VP else alone_ + o[:, :, None, :, 1]).flatten(2), *((tr_,) if GV > 16 else ()), *((tonew, Sp_.flatten(2), *((Sn_.flatten(2),) if NAMES else ()), *((o[..., 1],) if MET else ()), late_, leave_ if leave_ is not None else torch.ones_like(late_[..., :1])) if VP else ())], 2)
    o = o + t; w = o[..., 0]; w = w - w.mean(2, keepdim=True)
    if FIRM: w = w / (1 + (w * w).sum(2, keepdim=True) / FIRM ** 2).sqrt()
    return w, lin(p, 'val', h)[..., 0], o[..., 1], (hm, torch.cat([Sm, S2m if opts & 256 else S2], 2), torch.cat([look.flatten(2), lampl, sound, felt.to(look.dtype)], 2), led, *(bank_ if opts & BANK else ()), *lead_)
DOUBT = __import__('os').environ.get('DOUBT', '1') == '1'
def mended(k, dt): L = 2 * k.abs().clamp(1e-6, .999999).log(); return torch.where(dt >= 1, torch.ones_like(L), torch.expm1(L) / torch.expm1(L / dt))
def fresh(M, n, dt=torch.float32, opts=0): z = lambda *s: torch.zeros(M, n, *s, device=DEV, dtype=dt); return z(H), z(2 * Q, P), z(K * D + 1 + W + 17), (torch.eye(A, device=DEV, dtype=dt) * (.6 if opts & 8 else 1.) + (.1 if opts & 8 else 0.)).expand(M, n, A, A).clone(), *((z(GB, Q, CB), z(WIDTH5 if opts & FOOD else GB)) if opts & BANK else ()), *((z(17),) if opts & BANK and opts & SCENE else ()), *((z(A, A),) if opts & LEAD else ())
def felt_of(look, e, a, r, al): B = len(e); i = torch.arange(B, device=DEV); return torch.cat([torch.cat([look, torch.zeros(B, 1, D, device=DEV, dtype=look.dtype)], 1)[i, e], torch.eye(A, device=DEV)[e], torch.eye(A, device=DEV)[a], r[:, None] * 10], 1) * al[:, None]
@torch.no_grad()
def sit(p, room, n, seed, opts, wipe=False, fed=False, say='true', watch=None):
    """M infants in the exam form of one room: right share among the asked beats, one number an infant"""
    M = len(p['where']); N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); I.Base.floor = .2 if fed else 0.; I.WH.say = say; w = (watch or I.WORLDS[room])(N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = fresh(M, n, opts=opts); felt = torch.zeros(N, 17, device=DEV); hit = ask = 0.; mis = [0., 0.]
    for _ in range(L):
        w.sense(); st = fresh(M, n, opts=opts) if wipe else st; look, al = w.look, w.alive.float(); lg, _, _, st = beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); hit = hit + V(ok & pr).sum(1); ask = ask + V(pr).sum(1); felt = felt_of(look, e, a, w.savour if opts & TASTE else r, al)
        led = st[3].view(N, A, A); led[torch.arange(N, device=DEV)[al > 0], a[al > 0]] = torch.eye(A, device=DEV)[e[al > 0]]
        if watch: q = w.wrong[-1]; mis[0] = mis[0] + V(ok & q).sum(1); mis[1] = mis[1] + V(q).sum(1)
    I.Base.floor = 0.; I.WH.say = 'true'; return (hit / ask.clamp(min=1)).cpu() if not watch else (mis[0] / mis[1].clamp(min=1)).cpu()
class Misled(I.WORLDS['G']):
    """room G that also notes the asked pairs in which the mean feeling so far would choose the wrong one"""
    def start(s): super().start(); s.sum = torch.zeros(s.n, s.m, device=DEV); s.cnt = torch.zeros(s.n, s.m, device=DEV); s.wrong = []
    def sense(s): super().sense(); d = (s.look[:, :, None] - s.base[:, None]).abs().sum(3); s.who = d.argmin(2); s.real = s.look.abs().sum(2) > 1e-6; mean = (s.sum / s.cnt.clamp(min=1)).gather(1, s.who); good, bad = s.v.argmax(1), s.v.argmin(1); s.wrong.append(s.probe & (mean[s.i, good] < mean[s.i, bad]))
    def step(s, a): e = s.eff(a); j = e.clamp(max=K - 1); v = torch.where(e < K, s.v[s.i, j], 0.); on = ((e < K) & s.real[s.i, j]).float(); who = s.who[s.i, j]; s.wrong[-1] = s.wrong[-1] & s.alive; r = super().step(a); s.sum[s.i, who] += v * on; s.cnt[s.i, who] += on; return r
def exam(p, rooms, n, seed, opts):
    out = {}
    for k in rooms:
        if k == 'H': a = sit(p, k, n, seed, opts); b = torch.maximum(sit(p, k, n, seed, opts, say='silent'), sit(p, k, n, seed, opts, say='swapped'))
        else: a = sit(p, k, n, seed, opts, fed=True); b = sit(p, k, n, seed, opts, wipe=True, fed=True)
        out[k] = (a, b, a - (b if k == 'H' else b.clamp(min=F.FLOOR.get(k, 0))))
    if 'G' in rooms: out['misled'] = sit(p, 'G', n * 2, seed, opts, fed=True, watch=Misled)
    return out
import math
SHUT = -30.      # the dial of a foot that is not there
PAT = os.environ.get('PATCHES', 'L P LL LP LA LS PA PS LE PE').split() if os.environ.get('PAIRS', '0') != '0' else []; VP = len(PAT); NUM = dict(L=D + 1, P=A, A=2, S=W, E=W, N=W, C=1); NAMES = int(os.environ.get('NAMES', 0)); NW = W * NUM['L'] ** 2 * (NAMES > 0); KEEPN = float(os.environ.get('KEEPN', .999)); assert NAMES or not any('C' in x for x in PAT)
WHOLE = (GB > 16 or VP > 0) and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); GV = GB + VP; G1 = GV + WHOLE; PACE0, PACE1, LOUDP = (float(os.environ.get(k, v)) for k, v in (('PACE0', .5), ('PACE1', 3), ('LOUDP', 1)))
MET, AWAKE = int(os.environ.get('MET', 1)), int(os.environ.get('AWAKE', 0)); END = 8 if MET else 4; NC = lambda x: int(x.split('~')[1]) if '~' in x else math.prod(NUM[c] for c in x); PC = [NC(x) for x in PAT]; CUT = [sum(PC[:i]) for i in range(VP + 1)]; O1 = GB + G1 + G1 * A; WIDTH5 = O1 + (GV + (W + Q * CUT[-1] + NW + END if VP else 0) if GV > 16 else 0)      # st[5]: old reckoning | food reckoning | foretellings | how much each voice was heard | the sound before | what lies on the patches
def two(thing): u = thing / (thing.square().sum(-1, keepdim=True) + .01).sqrt(); return (u[..., None] * u[..., None, :]).flatten(-2)      # a look times itself: which colour with which shape (64 cells)
def names(st, look):      # the board read backwards: the sound that came with a touch of a thing that looks so (M n .. 8)
    S = st[5][..., -END - NW:-END].view(*st[5].shape[:2], W, -1)[..., :D * D]; return torch.einsum('mnwc,mn...c->mn...w', S, two(look))
LETGO, DOOR = float(os.environ.get('LETGO', 0)), float(os.environ.get('DOOR', 3)); LETNUM = [float(x) for x in os.environ.get('LETNUM', '').split(',') if x]      # LETNUM=1.33,.23,.836 : the form without a chosen number, for one brain: how far a new life of childhood misses (squared), how many looks that is worth, how much of the last looks is kept (measured by door3.py)
def belief(p, Fe):      # how much every voice is believed: sheets, patches, the old self as one
    ln = torch.cat([p['bank.trust'][:, None, 1:], p['pair.trust'][:, None]], 2); s = p['bank.trust'][:, None, :1].exp(); return torch.cat([ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]], 2).softmax(2)
def let_go(p, Fe, Pd, felt, did, late, aw=1.):      # -> what is left of the board and of the reckoning (M n 1), and how it has been missing lately
    b_ = belief(p, Fe) * aw; E = (b_ * Pd).sum(2, keepdim=True) / b_.sum(2, keepdim=True); got = felt[..., 16:17]; m = (E - got) ** 2 * did; R_, n_, c_ = late.split(1, -1); L = p['pair.let'][:, None] if 'pair.let' in p else torch.tensor([0., 0., 1 / 64, LETNUM[0], *LETNUM, 1., 0.], device=felt.device)[None, None] if LETNUM else None
    if L is None or L.shape[-1] == 2:      # the first form, two chosen numbers: how much, and from where on
        k, a = (L[..., :1], L[..., 1:]) if L is not None else (LETGO, DOOR); far = m / ((R_ + 4) / (n_ + 2) + .3) * (E > got); g_ = (-k * ((far - a) / 2 + .5).clamp(min=0, max=1)).exp(); return g_.detach(), torch.cat([.95 ** did * R_ + m, .95 ** did * n_ + did, c_], -1).detach()
    # the second form (12-30 05:12), no chosen number: how likely is it that the room has changed, given how far it missed; just so much is let go.  h how often rooms changed in its childhood (one in 64 looks); v how far it misses when all is new, r0 = v; n0 how sure that is at birth, keep how fast "lately" fades: measured for every brain in the rooms of its childhood (door2.py).  Ten numbers a copy: Student's law; nine: Gauss's.  one: only when it is worse than foretold.  add: the evidence of look after look is summed, never below nothing (Page 1954), else every look is judged by itself
    #   a change point reckoned look by look: Adams & MacKay 2007; the short form with one run length: Nassar, Wilson, Heasly & Gold 2010; large surprise as the call to start afresh: Yu & Dayan 2005, Bouret & Sara 2005 (looked up 12-30)
    #   tail: how far it usually misses is itself only known from a few looks, so a big miss is less of a wonder (Student's law with as many degrees as looks it rests on; the exact form of Adams & MacKay for an unknown spread), else Gauss's
    h, v, r0, n0, keep, one, add = (x[..., None] for x in L[..., 2:9].unbind(-1)); s2 = (R_ + r0 * n0) / (n_ + n0); law = lambda nu, s_: torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - .5 * (nu * s_).log() - (nu + 1) / 2 * torch.log1p(m / (nu * s_)); l_ = (law(n0, v) - law(n_ + n0, s2) if L.shape[-1] == 10 else .5 * (s2 / v).log() + m / 2 * (1 / s2 - 1 / v)) * did; l_ = torch.where((one > 0) & (E <= got), l_.clamp(max=0), l_); c_ = torch.where(add > 0, (c_ + l_).clamp(min=0), l_); w_ = (c_ + (h / (1 - h)).log()).sigmoid() * did; left = (1 - w_) * keep ** did
    return (1 - w_).detach(), torch.cat([left * R_ + m, left * n_ + did, c_ * (1 - w_)], -1).detach()
FOLDS = {}
def fold(y, u):      # a product of senses laid onto few cells: every one of its cells goes to a cell drawn by lot with a sign drawn by lot (always the same lots); as long afterwards as before
    if y not in FOLDS: x, _, w_ = y.partition('~'); tot = math.prod(NUM[c] for c in x); q = torch.Generator().manual_seed(sum(ord(c) * 31 ** i for i, c in enumerate(y))); F_ = torch.zeros(tot, int(w_)); F_[torch.arange(tot), torch.randint(0, int(w_), (tot,), generator=q)] = torch.randint(0, 2, (tot,), generator=q).float() * 2 - 1; FOLDS[y] = F_.to(DEV)
    v = u @ FOLDS[y].to(u.dtype); return v * ((u.square().sum(-1, keepdim=True) + 1e-9) / (v.square().sum(-1, keepdim=True) + 1e-9)).sqrt()
def lit(tone, before, now, called):      # how much every voice has to say at this look (M n GV): a sheet always, a patch only if all it listens to is there
    q = lambda x: x.square().sum(-1, keepdim=True) / (x.square().sum(-1, keepdim=True) + .01); one = torch.ones_like(tone[..., :1]); l = dict(L=one, P=one, A=one, S=q(tone), E=q(before), N=q(now), C=called ** 2 if called is not None else one); return torch.cat([one.expand(*one.shape[:-1], GB), *(math.prod((l[c] for c in y.partition('~')[0]), start=one) for y in PAT)], -1)
def patches(thing, place, rest, lamp, tone, before, now, called=None):
    """what every patch hears of one choice: thing (None: rest), place one-hot over three, rest 0/1 (M n 1), lamp (M n 1), the sound now, the sound before, and N: the sound that is heard at this very look (when a thing is touched, the sound that came with the touch: its name; asked for by the speech seat, 12-30 04:42) -> (M n cells)"""
    unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); f = dict(L=torch.cat([unit(thing), rest], -1), P=torch.cat([place, rest], -1), A=torch.cat([lamp, 1 - lamp], -1), S=unit(tone), E=unit(before), N=unit(now), C=called); out = []
    for y in PAT:
        x, _, w_ = y.partition('~'); u = f[x[0]]
        for c in x[1:]: u = (u[..., None] * f[c][..., None, :]).flatten(-2)
        out.append(fold(y, u) if w_ else u)
    return torch.cat(out, -1)
def each(S, u): return torch.stack([torch.einsum('mnqc,mn...c->mn...q', S[..., CUT[v]:CUT[v + 1]], u[..., CUT[v]:CUT[v + 1]]) for v in range(VP)], 2)      # what every patch answers by itself: M n V .. Q
def newborn_sheets(n, dice, feet=None, loud=None):
    """n sheets as thrown at birth, with few feet: 2 or 3 to a sheet, each landing by lot on one of the five senses, with return (twice on the look: two sets of wires, multiplied)"""
    feet = [int(c) for c in (feet or os.environ.get('FEET', '23'))]; loud = float(loud or os.environ.get('LOUD', 2)); q = torch.Generator().manual_seed(960000 + int(dice)); c = n * CB; u = lambda *z_: (torch.rand(*z_, generator=q) * 2 - 1) * 3; ear = torch.zeros(5, n); two = torch.full((n,), SHUT)
    for j in range(n):
        k = feet[int(torch.randint(len(feet), (1,), generator=q))]; pick = torch.randint(5, (k,), generator=q); ear[pick, j] = 1.
        if int((pick == 0).sum()) > 1: two[j] = 4.
    return {'bank.look': u(c, D) * loud, 'bank.near': torch.zeros(c, D), 'bank.place': u(c, K), 'bank.lamp': u(c, 2), 'bank.sound': u(c, W), 'bank.past': u(c, 17) * .6, 'bank.rest': u(c) * .5, 'bank.ear': ear * 4 - 2, 'bank.pace': torch.stack([u(n) * .5 - .5, u(n) * .8 + .5]), 'bank.look2': u(c, D) * loud, 'bank.rest2': u(c) * .5, 'bank.two': two}
def widened(sd, dice=None):
    """a brain with fewer sheets than this program has gets newborn ones beside its own"""
    if GV == 16 or 'bank.trust' not in sd: return sd
    sd = {k: v.float() for k, v in sd.items()}; t = sd['bank.trust']; g = t.numel() - 1; n = GB - g
    if not WHOLE: sd.pop('bank.old', None)
    if 'bank.two' not in sd: sd.update({'bank.look2': torch.zeros(g * CB, D), 'bank.rest2': torch.zeros(g * CB), 'bank.two': torch.full((g,), SHUT)})
    if VP and 'pair.pace' not in sd: sd['pair.pace'], sd['pair.trust'] = torch.tensor([[PACE0], [PACE1]]).expand(2, VP).clone(), t[1:].mean().expand(VP).clone()
    if n <= 0:
        if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3); sd['bank.trust'] = t
        return sd
    for k, v in newborn_sheets(n, os.environ.get('BORN', 1) if dice is None else dice).items(): sd[k] = torch.cat([sd[k], v], 1 if k in ('bank.ear', 'bank.pace') else 0)
    if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3)      # the old sharpness goes on ruling among the grown; the first number of bank.trust is now how sharply food is weighed
    sd['bank.trust'] = torch.cat([t, t[1:].mean().expand(n)])
    if 'bank.mind' in sd: sd['bank.mind'] = torch.cat([sd['bank.mind'], torch.zeros(n * CB, H)])
    if 'bank.mear' in sd: sd['bank.mear'] = torch.cat([sd['bank.mear'], torch.full((n,), SHUT)])
    return sd
def as_one(p, Lr, Fe):
    """the old self as one voice: how much every sheet is heard, and how the grown share their voice among themselves.  The last place of Fe is the reckoning of the whole old self"""
    ln = p['bank.trust'][:, None, 1:]; ln = torch.cat([ln, p['pair.trust'][:, None]], 2) if VP else ln; s = p['bank.trust'][:, None, :1].exp(); own = (-p['bank.old'][:, None, :1].exp() * Lr[..., :16] + ln[..., :16]).softmax(2); z = torch.cat([ln - s * Fe[..., :GV], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GV:]], 2).softmax(2); return torch.cat([z[..., :16] + z[..., GV:] * own, z[..., 16:GV]], 2).detach(), own.detach()
def trusted(st): return torch.cat([st[5][..., O1:O1 + GV], *((st[5][..., -1:],) if VP else ())], -1) if GV > 16 else st[5][..., GB:2 * GB]      # what the push must be told of a look: with more than sixteen sheets how much each was heard, else what each has missed of the food
def wide_state(st):
    """a life begun with fewer sheets goes on with more: the new ones have written nothing yet"""
    m, n, g = st[4].shape[:3]
    if g >= GB and st[5].shape[-1] >= WIDTH5: return st
    z = lambda *s: torch.zeros(m, n, *s, device=st[4].device, dtype=st[4].dtype); o = st[5]; f = o.shape[-1] > g; return (*st[:4], torch.cat([st[4], z(GB - g, Q, CB)], 2), torch.cat([o[..., :g], z(WIDTH5 - g)], 2), *st[6:])
def load(files): sd = [widened(torch.load(f, weights_only=True, map_location='cpu')) for f in files]; q = {k: torch.stack([s[k].float() for s in sd]).to(DEV) for k in sd[0] if k not in ('bank.look', 'bank.near', 'bank.place', 'bank.lamp', 'bank.sound', 'bank.past', 'bank.rest', 'bank.ear', 'bank.pace', 'bank.trust', 'bank.mind', 'bank.mear', 'hand.prior', 'hand.pace', 'eye', 'after.weight', 'gain.weight', 'back.weight', 'ask.weight', 'wide.weight', 'eye2.weight', 'read2.weight', 'past.weight', 'rest.key', 'rest.where', 'bind.weight', 'beat.weight', 'beat.bias')}; q.update({k: torch.stack([s.get(k, torch.zeros(z)).float() for s in sd]).to(DEV) for k, z in (('after.weight', (P, K * D)), ('gain.weight', (128, H)), ('back.weight', (3 * H, K * Q + Q)), ('ask.weight', (P, H)), ('wide.weight', (P, D + K + 1 + W)), ('bank.look', (PB, D)), ('bank.near', (PB, D)), ('bank.place', (PB, K)), ('bank.lamp', (PB, 2)), ('bank.sound', (PB, W)), ('bank.past', (PB, 17)), ('bank.rest', (PB,)), ('bank.ear', (5, GB)), ('bank.pace', (2, GB)), ('bank.trust', (1 + GB,)), ('bank.mind', (PB, H)), ('bank.mear', (GB,)), ('hand.prior', (A, A)), ('hand.pace', (2,)), ('eye2.weight', (P, D)), ('read2.weight', (128, Q)), ('past.weight', (P, 17)), ('rest.key', (P,)), ('rest.where', (128,)), ('bind.weight', (P, D + K + 1 + W + 17)), ('beat.weight', (3, 51 + H)), ('beat.bias', (3,)))}); return q
if __name__ == '__main__' and sys.argv[1] == 'check':
    import engine as E; from engine import RECORD, KINDS, rooms, named, push, live as go
    th = E.born([1, 2, 3, 4, 5, 6]); g = torch.Generator(device=DEV).manual_seed(4); th = th + .15 * torch.randn(th.shape, generator=g, device=DEV) * (th.abs().mean()); opts = torch.tensor([0, 1, 2, 3, 4, 7], dtype=torch.int32, device=DEV); kinds = rooms([{k: 7 for k in KINDS}] * 6)
    for k_, s_ in (('after.weight', .3), ('gain.weight', .1)): a_, b_, _z = E.OFF[k_]; th[:, a_:b_] = s_ * torch.randn(6, b_ - a_, generator=g, device=DEV)
    X, a, LP, V_, R, mk, end, hand = go(th, kinds, 9, opts=opts); M, T, n = a.shape; al = (mk & 1).double(); al_ = al.float(); last = torch.zeros(M, T, n, 24, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & 2) > 0).view(M, 1, 1, 1); adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V_ + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV)
    with torch.no_grad(): mine = named(push(th, X, a, lp0, adv, ret, R, mk, hand, last, opts))
    worst = {}
    for m in range(M):      # one infant after another, for each has its own gifts
        ps = {k: v[m:m + 1].double().detach().requires_grad_() for k, v in named(th).items()}; st = fresh(1, n, torch.double); lp, v, fo = [], [], []; op = int(opts[m]); Xd = X[m:m + 1].double()
        for t in range(T):
            x = Xd[:, t]; o = beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, torch.arange(n), aa]); v.append(o[1][0]); fo.append(o[2][0, torch.arange(n), aa])
            if t + 1 < T: led = st[3].clone(); on = al[m, t] > 0; e = Xd[0, t + 1, :, 34 + 8:34 + 12]; led[0, torch.arange(n, device=DEV)[on], aa[on]] = e[on]; st = (st[0], st[1], st[2], led)
        lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al[m]).sum() / al[m].sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - R[m].double() * 10) ** 2); G = dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True)))
        print('gifts', op, '| log chance, largest difference', float(((lp - LP[m]) * al[m]).abs().max()), 'worth', float(((v - V_[m]) * al[m]).abs().max()), '| push, largest relative difference', max((float((mine[k][m] - G[k][0]).norm() / G[k][0].norm()), k) for k in G if G[k] is not None), flush=True)
elif __name__ == '__main__':
    rooms, n, seed, opts, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
    for i in range(0, len(files), 4):
        fs = files[i:i + 4]; out = exam(load(fs), rooms, n, seed, opts)
        for m, f in enumerate(fs): print(os.path.basename(f)[:-3], '|', ' | '.join(f'{k} {float(out[k][0][m]):.3f}/{float(out[k][1][m]):.2f} {float(out[k][2][m]):+.3f}{"" if out[k][2][m] >= .15 else " X"}' for k in rooms), f"| misled {float(out['misled'][m]):.3f}" if 'G' in rooms else '', flush=True)
