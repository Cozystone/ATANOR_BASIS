"""Day and night in the memory of the old child (12-29 22:50).  No weight of the brain is changed.
By day the brain's own quick sheets (second sheet, joined bank) live by their own law as ever.  Under them lies a lasting part A, many cells wide: to every question it says what earlier days have left, and the sheets learn only what it does not say.
The day is also laid, unheard, into D: links of the same shape over the same cells.  At night D is taken over into A and the quick sheets are emptied for the morning.  Before the first night A is empty: a first day is, look for look, the old child.
    cells    f(k) = the w strongest of N fixed random mixings of the question k, less the next strongest, brought to length one (questions that are alike share cells, others hardly any)
    answer   sheet k + |k| A f(k)
    by day   sheet <- keep sheet + gain (post - |k| A f - sheet k) k'                keep, gain, k, post are the brain's own
             D <- D + min(1, gain |k|2) (lesson - |k| (A + D) f) / |k|  v'           v = f / (1 + c), scaled so that f'v = 1: the push goes to the cells least used in the days before (c)
    night    A <- A + D,  c <- c + the day's use,  D <- 0, sheets <- 0
Known family: complementary learning systems, two speeds in a link, delta rule, random features with winners (mushroom body, FlyHash, sparse distributed memory), counts as the diagonal of recursive least squares.  Nothing new.
use(J, arms): arm j gets the births j*B .. j*B+B-1.   kinds:  asis | empty (the sheets are emptied at night and nothing else) | night
options  count=1|0 ; teach=0 the lesson is the brain's own post, 1 what the brain's memory answers after the look (the sheets teach) ; lam share taken over at night
         hear=1 : a cell that already carried something last night is mended at once, and what is mended is heard (a cell never used before waits for the night); the sheets give up just that much, so that at the lived question the whole moves as the old law says.  2 : the same without the giving up.  In a first day no cell has been used: still the old child, look for look
         trust=x : how far the lasting part is believed today, one number a sheet set (1 in the morning): kappa <- kappa + x a'(post - kappa a) / a'a, kept in 0..1; what is said is kappa a.  The same thing the sixteen sheets of the bank have among themselves (those that foresaw best are listened to most), for the lasting part
         mean=1 : one cell more that always answers (what all lessons have in common, a running mean, taken over at night like the rest): the other cells hold only what departs from it, and trust weighs only them
         quiet=x : every lasting cell has a loudness for today (1 in the morning): a cell whose part of the answer goes against the lesson is turned down, x a look, one that goes with it up again, never above 1
         ctx=b : the lasting cells hear, beside the question, where we are: drive = question . R + b here . R'.   here = the after-image of the things that have been in view, one trace that fades by STAYS (env, .8) a look; every thing in it as the winners (ZW of Z) of a fixed random mixing of its look.  Two alike things met in two places are so laid in different cells (the founder's third piece, 12-29); nothing is told about whether a place is new or known
         what=b : and what thing the question is about: + b winners(its look) . R''    (the brain's own question stays the first part; for rest there is no thing)
         step=x : at most this share of a lesson is laid in the day's trace at one look (1: the brain's own gain, up to the whole of it): what comes back often in a day is laid down, what was seen once hardly
         yield=x : a lasting cell speaks 1 / (1 + x its use today): where the day itself has already spoken often, what earlier days left falls silent and the sheets hold it
         pool=c : the cells that answer are heard as far as they say the same thing: S = sum of the parts, E = sum of the parts squared, R = |S|2 / E (about 1 when they speak at cross purposes, as many as there are cells when they agree); heard: S R2 / (R2 + c2).  A linear overlay of n things in N cells answers a question it never met with a murmur of sqrt(n / N); cells that must agree fall silent there
         bind=1 : question, thing and place are not added but multiplied: a cell answers when all of them suit it (likeness of two askings = the product of the likenesses).   tone=1: and the sound in the air, light=1: and whether it is light (with bind only)
SPLIT=1 (env): in the bank every sheet has a lasting part of its own (its share of the N cells, w a sheet, over its own twelve-number question), says it with its own voice and is trusted, as ever, by how well quick and lasting together foresaw
one N, w, seed for a process (env CELLS, WIN, MIX); CELLS=0: no widening, f(k) = k"""
import torch, os
GIFTS = 1901858568
def arm(s):
    k, _, r = s.strip().partition(':'); d = dict(kind=k, count=1., teach=1., lam=1., hear=0., trust=0., mean=0., quiet=0., ctx=0., what=0., step=1., pool=0., bind=0., tone=0., light=0., **{'yield': 0.})
    for q in filter(None, r.split(',')): a, b = q.split('='); assert a in d; d[a] = float(b)
    assert k in ('asis', 'empty', 'night'); return d
def use(J, arms=None):
    DEV, K, DD, Ac, W, H, Q, P, GB, CB, PB, LAMB = J.DEV, J.K, J.D, J.A, J.W, J.H, J.Q, J.P, J.GB, J.CB, J.PB, J.LAMB; fresh0, beat0 = J.fresh, J.beat
    N, w, MIX = int(os.environ.get('CELLS', 4096)), int(os.environ.get('WIN', 51)), int(os.environ.get('MIX', 1)); plain = N == 0; N = PB if plain else N; SPLIT = os.environ.get('SPLIT', '0') == '1'; NG, WG = N // GB, int(os.environ.get('WING', 8))
    ar = [arm(s) for s in (arms or os.environ.get('ARMS', 'night').split(';'))]; S = len(ar); col = lambda f, dt=torch.float32: torch.tensor([f(a) for a in ar], device=DEV, dtype=dt)
    on_, empt, cnt, tch, lam, hear = col(lambda a: a['kind'] == 'night'), col(lambda a: a['kind'] != 'asis'), col(lambda a: a['count']), col(lambda a: a['teach']), col(lambda a: a['lam']), col(lambda a: a['hear']); tru, avg, qui = col(lambda a: a['trust']), col(lambda a: a['mean']), col(lambda a: a['quiet']); hea, wha = col(lambda a: a['ctx']), col(lambda a: a['what']); stp, yie = col(lambda a: a['step']), col(lambda a: a['yield']); yields = bool((yie > 0).any()); pol = col(lambda a: a['pool']); pools = bool((pol > 0).any()); bnd, ton, lig = col(lambda a: a['bind']), col(lambda a: a['tone']), col(lambda a: a['light']); places = bool((hea > 0).any() or (wha > 0).any()); Z, ZW, STAYS = int(os.environ.get('Z', 512)), int(os.environ.get('ZW', 8)), float(os.environ.get('STAYS', .8)); quiets = bool((qui > 0).any()); some, hers = bool(on_.any()), bool((hear > 0).any())
    R = {} if plain else {s: torch.randn(d, N, generator=torch.Generator(device=DEV).manual_seed(1000 * MIX + s), device=DEV) for s, d in ((2, P), (3, PB))}
    g_ = lambda s: torch.Generator(device=DEV).manual_seed(1000 * MIX + s); RZ, RC, RW = (torch.randn(DD, Z, generator=g_(11), device=DEV), {s: torch.randn(Z, N, generator=g_(20 + s), device=DEV) for s in (2, 3)}, {s: torch.randn(Z, N, generator=g_(30 + s), device=DEV) for s in (2, 3)}) if places else (None, {}, {}); RS, RL = {s: torch.randn(W, N, generator=g_(40 + s), device=DEV) for s in (2, 3)}, {s: torch.randn(2, N, generator=g_(50 + s), device=DEV) for s in (2, 3)}
    def code(x):      # .. D -> which ZW of Z cells, how strongly (length one, nought for nothing)
        ln = x.norm(dim=-1, keepdim=True); tv, ti = (x / (ln + 1e-9) @ RZ).topk(ZW + 1, -1); v = tv[..., :ZW] - tv[..., ZW:]; return ti[..., :ZW], v / (v.norm(dim=-1, keepdim=True) + 1e-9) * (ln > 1e-3)
    def view(look):      # M n K D -> M n Z : the things in view, together, each as its winners; an empty place in the view (all noughts) is nothing
        ln = look.norm(dim=3, keepdim=True); tv, ti = (look / (ln + 1e-9) @ RZ).topk(ZW + 1, 3); v = tv[..., :ZW] - tv[..., ZW:]; v = v / (v.norm(dim=3, keepdim=True) + 1e-9) * (ln > 1e-3); M, n = look.shape[:2]; return torch.zeros(M, n, Z, device=DEV).scatter_add_(2, ti[..., :ZW].reshape(M, n, -1), v.reshape(M, n, -1))
    RG = torch.randn(GB, CB, NG, generator=torch.Generator(device=DEV).manual_seed(1000 * MIX + 7), device=DEV) if SPLIT else None
    def cellg(k):      # the same for each sheet by itself: k M n m 16 12 -> cells counted through (M n m 16 w), strength (length one a sheet)
        ln = k.norm(dim=4, keepdim=True) + 1e-9; tv, ti = torch.einsum('mnkgc,gcj->mnkgj', k / ln, RG).topk(WG + 1, 4); v = tv[..., :WG] - tv[..., WG:]; return ti[..., :WG] + torch.arange(GB, device=DEV)[:, None] * NG, v / (v.norm(dim=4, keepdim=True) + 1e-9), ln
    def sayg(A_, c, lo=None):      # M n m 16 Q
        i, v, ln = c; M, n, m, G_, w_ = i.shape; l = A_.gather(3, i.reshape(M, n, 1, -1).expand(M, n, Q, m * G_ * w_)).view(M, n, Q, m, G_, w_)
        if quiets and lo is not None: l = l * lo.gather(2, i.reshape(M, n, -1)).view(M, n, 1, m, G_, w_)
        return ((l * v[:, :, None]).sum(5) * ln[:, :, None, ..., 0]).permute(0, 1, 3, 4, 2)
    def cells(s, k, here=None, thing=None, air=None):      # which cells answer, how strongly (length one), and the length of the question
        if J.tap is not None: J.tap.append((s, k))
        ln = k.norm(dim=3, keepdim=True) + 1e-9; u = k / ln
        if plain: return torch.arange(k.shape[3], device=DEV).expand(k.shape), u, ln
        d_ = u @ R[s]
        if here is not None:
            pl_d = torch.cat([(here[0] @ RC[s])[:, :, None], (here[1] @ RC[s])[:, :, None].expand(*k.shape[:2], K + 1, N)], 2); th_d = sum(thing[1][..., j_:j_ + 1] * RW[s][thing[0][..., j_]] for j_ in range(ZW)); no = (thing[1].abs().sum(3, keepdim=True) == 0).float(); add = d_ + pl_d + th_d
            if (bnd > 0).any():
                snd, lmp = air; B_ = len(k) // S; q_ = lambda v: v.repeat_interleave(B_)[:, None, None, None]; quiet_ = (snd.norm(dim=-1, keepdim=True) < 1e-3).float(); sd = (snd / (snd.norm(dim=-1, keepdim=True) + 1e-9)) @ RS[s] * W ** 0 + quiet_; sd = 1 + q_(ton) * (sd - 1); ld = lmp @ RL[s]; ld = 1 + q_(lig) * (ld - 1)
                mul = d_ * torch.where(q_(hea) > 0, pl_d, 1.) * torch.where(q_(wha) > 0, th_d + no, 1.) * sd * ld; add = torch.where(q_(bnd) > 0, mul, add)
            d_ = add
        tv, ti = d_.topk(w + 1, 3); v = tv[..., :w] - tv[..., w:]; return ti[..., :w], v / (v.norm(dim=3, keepdim=True) + 1e-9), ln
    def links(A_, i): M, n, m, w_ = i.shape; return A_.gather(3, i.reshape(M, n, 1, m * w_).expand(M, n, Q, m * w_)).view(M, n, Q, m, w_)
    def used(U, i): M, n, m, w_ = i.shape; return U[:, :, :N].gather(2, i.reshape(M, n, m * w_)).view(M, n, m, w_)
    def ofall(l, c): return (l * c[1][:, :, None]).sum(4).transpose(2, 3) * c[2]
    def says(A_, D_, U, c, per, lo=None):      # what is heard: the lasting part, and of the day's trace the cells that carried something before (hear)
        l = links(A_, c[0])
        if quiets: M, n, m, w_ = c[0].shape; l = l * lo.gather(2, c[0].reshape(M, n, m * w_)).view(M, n, 1, m, w_)
        if yields: M, n, m, w_ = c[0].shape; l = l / (1 + per(yie)[..., None, None] * U[:, :, N:].gather(2, c[0].reshape(M, n, m * w_)).view(M, n, m, w_))[:, :, None]
        if hers: l = l + links(D_, c[0]) * ((used(U, c[0]) > 0) & (per(hear)[..., None, None] > 0))[:, :, None]
        if pools:
            pa = l * c[1][:, :, None]; S_ = pa.sum(4); R_ = (S_ * S_).sum(2) / ((pa * pa).sum((2, 4)) + 1e-9); c2 = per(pol) ** 2 if pol.dim() == 1 else 0.; return S_.transpose(2, 3) * (R_ * R_ / (R_ * R_ + c2[..., None] + 1e-9))[..., None] * c[2]
        return ofall(l, c)
    def hush(A_, c, lo, e, per):      # e: what the lasting cells should have said less what they said; each cell's own part is a loudness times f A
        i, v, ln = (x[:, :, 0] for x in c); part = links(A_, c[0])[:, :, :, 0] * (v * ln)[:, :, None]; up = (part * e[..., None]).sum(2) / ((part * part).sum((2, 3))[..., None] + 1e-3); lo.scatter_add_(2, i, per(qui)[..., None] * up * i.shape[2] ** .5); return lo.clamp_(0, 1)
    cut = lambda c, a, b: tuple(x[:, :, a:b] for x in c)
    ein = lambda x, w_: torch.einsum('mn...i,moi->mn...o', x, w_); lin = J.lin; out = lambda e, k: e[..., None] * k[..., None, :]; o_ = lambda v: v[..., None, None]
    def fresh(M, n, dt=torch.float32, opts=0):      # ..., for the second sheet A, D, c ; the same for the bank ; and last, as ever, where acts lead.   c: the first N numbers are the use up to last night, the next N that of the day.  Empty parts take no room until they are written in
        st = fresh0(M, n, dt, opts); e = lambda *s: torch.zeros([1] * (2 + len(s)), device=DEV).expand(M, n, *s); a = N if some else 1
        return (*st[:6], e(Q, a), e(Q, a), e(2 * a), e(Q, a), e(Q, a), e(2 * a), torch.ones(M, n, 2, device=DEV), torch.zeros(M, n, 2, 3, Q, device=DEV), torch.ones(1, 1, 1, device=DEV).expand(M, n, 2 * a), torch.zeros(M, n, Z if places else 1, device=DEV), *st[6:])
    @torch.no_grad()
    def beat(p, look, store, lamp, sound, felt, st, opts, el=None):
        assert opts == GIFTS and el is None and len(st) == 17; M, n = look.shape[:2]; B = M // S; assert B * S == M; per = lambda v: v.repeat_interleave(B)[:, None]
        h, SS, last, led, Sb, Lr, A2, D2, U2, A3, D3, U3, bel, MB, loud, pl_, dv = st; loud = loud if loud.is_contiguous() or not quiets else loud.contiguous(); D2, U2, D3, U3 = (y if y.is_contiguous() else y.contiguous() for y in (D2, U2, D3, U3)); F1, F2 = SS[:, :, :Q], SS[:, :, Q:]; lampl = lamp[..., None]; was_at = pl_; pl_ = STAYS * pl_ + view(look) if places else pl_; here = tuple(per(hea)[..., None] * y_ / (y_.norm(dim=2, keepdim=True) + 1e-9) for y_ in (was_at, pl_)) if places else None; about = None      # what is laid down belongs to where it was lived, what is asked to where we are
        if places: i_, v__ = code(torch.cat([felt[:, :, None, :DD], look, 0 * look[:, :, :1]], 2)); about = (i_, v__ * per(wha)[..., None, None])
        x = torch.cat([look.flatten(2), sound, store[..., None], lampl, felt], 2); key = ein(look, p['look.weight'])
        a = ein(x, p['cell.weight_ih_l0']) + p['cell.bias_ih_l0'][:, None]; b = ein(h, p['cell.weight_hh_l0']) + p['cell.bias_hh_l0'][:, None]; r, z = (a[..., :2 * H] + b[..., :2 * H]).sigmoid().split(H, 2); c_ = torch.tanh(a[..., 2 * H:] + r * b[..., 2 * H:]); h = (1 - z) * c_ + z * h
        pre = torch.tanh(lin(p, 'pre', torch.cat([h, x], 2))) / P ** .5; lg_ = lin(p, 'gate', h); g, keep = lg_.sigmoid().unbind(2); G2 = 2 * g; post = torch.tanh(lin(p, 'post', h)); live, tau = per(on_)[..., None], per(tch)[..., None]; gives = per((hear == 1).float())[..., None]
        def lay(A_, D_, U, c, share, lesson):      # the day's trace: written in place; gives back by how much what is heard at the lived question has moved
            i, v, ln = c; l = links(A_, i) + links(D_, i); err = (lesson - ofall(l, c)[:, :, 0]); u_ = used(U, i)[:, :, 0]; i, v, ln = i[:, :, 0], v[:, :, 0], ln[:, :, 0]; q_ = v / (1 + per(cnt)[..., None] * u_); q_ = q_ / ((v * q_).sum(2, keepdim=True) + 1e-9); share = torch.minimum(share, per(stp)[..., None]); mv = (share * live).clamp(max=1) * err
            D_.scatter_add_(3, i[:, :, None].expand(M, n, Q, i.shape[2]), (mv / ln)[..., None] * q_[:, :, None]); U.scatter_add_(2, i + N, (share * live).clamp(max=1) * v * v * i.shape[2]); return mv * (v * q_ * (u_ > 0)).sum(2, keepdim=True) * gives
        believe = lambda k_, a_, y_: (k_ + per(tru)[..., None] * (a_ * (y_ - k_ * a_)).sum(2, keepdim=True) / ((a_ * a_).sum(2, keepdim=True) + 1e-3)).clamp(0, 1)
        def common(MB, j, share, lesson, ln):      # what all lessons have in common: a running mean over the whole life, heard from the next morning
            s_ = share.clamp(max=1) * live * per(avg)[..., None]; c_m = MB[:, :, j, 2] + s_; e_m = lesson / (ln + 1e-6) - MB[:, :, j, 0] - MB[:, :, j, 1]; d_m = MB[:, :, j, 1] + s_ / (c_m + 1e-6) * e_m * (ln > 1e-3); MB = MB.clone(); MB[:, :, j, 1] = d_m; MB[:, :, j, 2] = c_m; return MB, (MB[:, :, j, 0] + d_m) * ln
        # first sheet: as ever
        err = post - (F1 * pre[..., None, :]).sum(3); F1 = F1 * o_(keep) + out(G2[..., None] * err, pre); q = torch.einsum('mnqp,mnkp->mnkq', F1, key)
        air = None
        # second sheet: what happened, in its setting
        e_ = felt[..., DD:DD + K]; on = e_.sum(2, keepdim=True); l_ = last[..., :K * DD].view(M, n, K, DD); la_, fe_ = last[..., K * DD:K * DD + 1 + W], last[..., K * DD + 1 + W:]; rested = felt[..., DD + K:DD + K + 1]; did = on + rested; v_ = p['wide.weight']; lamps = torch.cat([lampl, sound], 2); tot = look.sum(2); was_ = l_.sum(2); others = was_ - (l_ * e_[..., None]).sum(2); eye_ = torch.eye(K, device=DEV)
        p2 = torch.tanh(ein(felt[..., :DD], p['eye2.weight']) + rested * p['rest.key'][:, None] + ein(torch.cat([(l_ * (1 - e_)[..., None]).sum(2) * did, e_, la_ * did], 2), v_)) / P ** .5
        near = torch.cat([tot[:, :, None] - look, tot[:, :, None]], 2); place = torch.cat([eye_, torch.zeros(1, K, device=DEV)])[None, None].expand(M, n, K + 1, K); set_ = torch.cat([near, place, lamps[:, :, None].expand(M, n, K + 1, 1 + W)], 3)
        tw, tr = la_[..., 1:][:, :, None], sound[:, :, None].expand(M, n, K + 1, W); lw2, lr2 = la_[..., :1][:, :, None], lampl[:, :, None].expand(M, n, K + 1, 1); air = (torch.cat([tw, tr], 2), torch.cat([torch.cat([lw2, 1 - lw2], 3), torch.cat([lr2, 1 - lr2], 3)], 2)) if places else None
        ask = torch.tanh(torch.cat([ein(look, p['eye2.weight']), p['rest.key'][:, None, None].expand(M, n, 1, P)], 2) + ein(set_, v_)); said = 0.
        if some: c = cells(2, torch.cat([p2[:, :, None], ask], 2), here, about, air); cw, cr = cut(c, 0, 1), cut(c, 1, None); l2 = p2.norm(dim=2, keepdim=True); m2 = MB[:, :, 0, 0] * l2; raw2 = says(A2, D2, U2, cw, per, loud[:, :, :N])[:, :, 0]; b2 = believe(bel[..., :1], raw2, post - m2); said = bel[..., :1] * raw2 + m2
        if J.heard is not None and some: J.heard.append((2, said, post, (F2 * p2[..., None, :]).sum(3), on[..., 0] + rested[..., 0], l2[..., 0]))
        if quiets: loud = torch.cat([hush(A2, cw, loud[:, :, :N], post - said, per), loud[:, :, N:]], 2)
        err = post - said - (F2 * p2[..., None, :]).sum(3); F2 = F2 * o_(keep) + out(G2[..., None] * err, p2)
        if some:
            n2 = (p2 * p2).sum(2, keepdim=True); les = torch.where(tau > 0, (F2 * p2[..., None, :]).sum(3) + said, post); MB, mn = common(MB, 0, G2[..., None] * n2, les, l2); up = lay(A2, D2, U2, cw, G2[..., None] * n2, les - mn)
            if hers: F2 = F2 - out(up / (n2 + 1e-9), p2)
        q2 = torch.einsum('mnqp,mnkp->mnkq', F2, ask) + (b2[:, :, None] * says(A2, D2, U2, cr, per, loud[:, :, :N]) + MB[:, :, 0, 0][:, :, None] * ask.norm(dim=3, keepdim=True) if some else 0.)
        # the joined bank: sixteen sheets; questions 0,1 = the write (touched, rested), 2.. = the things in view and resting
        N1 = lambda v: v[:, :, None]; m_ = K + 3; no = torch.zeros(M, n, 1, DD, device=DEV); isr = torch.tensor([0., 1.] + [0.] * K + [1.], device=DEV)[None, None, :, None]
        thing = torch.cat([N1(felt[..., :DD]), no, look, no], 2); nears = torch.cat([N1(others), N1(was_), near], 2); pl = torch.cat([N1(e_), torch.zeros(M, n, 1, K, device=DEV), place], 2); lamq = torch.cat([la_[..., None, :1].expand(M, n, 2, 1), lampl[:, :, None].expand(M, n, K + 1, 1)], 2); tone = torch.cat([la_[..., None, 1:].expand(M, n, 2, W), sound[:, :, None].expand(M, n, K + 1, W)], 2); bef = torch.cat([fe_[:, :, None].expand(M, n, 2, 17), felt[:, :, None].expand(M, n, K + 1, 17)], 2)
        open_ = p['bank.ear'].sigmoid()[..., None].expand(M, 5, GB, CB).reshape(M, 5, 1, 1, PB); f_ = [torch.tanh(ein(thing, p['bank.look']) + isr * p['bank.rest'][:, None, None] + ein(nears, p['bank.near'])), torch.where(isr > 0, 1., torch.tanh(ein(pl, p['bank.place']))), torch.tanh(ein(torch.cat([lamq, 1 - lamq], 3), p['bank.lamp'])), torch.tanh(ein(tone, p['bank.sound'])), torch.tanh(ein(bef, p['bank.past']))]
        u_ = 1.
        for j_ in range(5): u_ = u_ * (1 + open_[:, j_] * (f_[j_] - 1))
        u_ = u_.view(M, n, m_, GB, CB); u_ = u_ / ((u_ ** 2).sum(4, keepdim=True) + 1e-4).sqrt(); pb = u_[:, :, 0] * on[..., None] + u_[:, :, 1] * rested[..., None]; askb = u_[:, :, 2:]; said = 0.
        lw_, lk_ = lg_[..., 0:1] + p['bank.pace'][:, None, 0], (lg_[..., 1:2] + p['bank.pace'][:, None, 1]).sigmoid()
        if some and SPLIT:
            c = cellg(torch.cat([pb[:, :, None], askb], 2)); cw, cr = tuple(x_[:, :, :1] for x_ in c), tuple(x_[:, :, 1:] for x_ in c); said = sayg(A3, cw, loud[:, :, N:])[:, :, 0]      # M n 16 Q
        elif some: c = cells(3, torch.cat([pb[:, :, None], askb], 2).flatten(3) / GB ** .5, here, about, air); cw, cr = cut(c, 0, 1), cut(c, 1, None); m3 = MB[:, :, 1, 0] * did; raw3 = says(A3, D3, U3, cw, per, loud[:, :, N:])[:, :, 0]; b3 = believe(bel[..., 1:], raw3, post - m3); said = bel[..., 1:] * raw3 + m3
        if J.heard is not None and some and not SPLIT: J.heard.append((3, said, post, torch.einsum('mng,mngqc,mngc->mnq', (-p['bank.trust'][:, None, :1].exp() * Lr + p['bank.trust'][:, None, 1:]).softmax(2), Sb, pb), did[..., 0], did[..., 0]))
        if quiets and not SPLIT: loud = torch.cat([loud[:, :, :N], hush(A3, cw, loud[:, :, N:], (post - said) * did, per)], 2)
        own = post[:, :, None] - said if SPLIT and some else (post - said)[:, :, None]; raw_ = own - torch.einsum('mngqc,mngc->mngq', Sb, pb); Sb = Sb * o_(lk_) + (2 * lw_.sigmoid()[..., None] * raw_)[..., None] * pb[..., None, :]
        Lr = LAMB * Lr + did * (raw_ ** 2).mean(3); tr_ = (-p['bank.trust'][:, None, :1].exp() * Lr + p['bank.trust'][:, None, 1:]).softmax(2)
        if some and SPLIT:      # every sheet's day is laid under that sheet: the lesson is what the sheet itself answers after the look (teach=1), what they answer together (2), or the brain's own (0)
            ans = torch.einsum('mngqc,mngc->mngq', Sb, pb) + said; tog = (tr_[..., None] * ans).sum(2, keepdim=True).expand_as(ans); T_ = tau[..., None]; les = torch.where(T_ > 1, tog, torch.where(T_ > 0, ans, post[:, :, None].expand_as(ans))); i, v, ln = (x_[:, :, 0] for x_ in cw)
            u_ = U3[:, :, :N].gather(2, i.reshape(M, n, -1)).view(i.shape); q_ = v / (1 + per(cnt)[..., None, None] * u_); q_ = q_ / ((v * q_).sum(3, keepdim=True) + 1e-9); sh = ((G2[..., None] if os.environ.get('PACE', '0') == '0' else 2 * lw_.sigmoid())[..., None] * did[..., None] * live[..., None]).clamp(max=1).expand(M, n, GB, 1); er = les - sayg(A3, cw)[:, :, 0] - sayg(D3, cw)[:, :, 0]      # M n 16 Q
            D3.scatter_add_(3, i.reshape(M, n, 1, -1).expand(M, n, Q, GB * WG), ((sh * er / ln).permute(0, 1, 3, 2)[..., None] * q_[:, :, None]).reshape(M, n, Q, -1)); U3.scatter_add_(2, i.reshape(M, n, -1) + N, (sh * v * v * WG).reshape(M, n, -1))
            if quiets:
                part = A3.gather(3, i.reshape(M, n, 1, -1).expand(M, n, Q, GB * WG)).view(M, n, Q, GB, WG) * (v * ln)[:, :, None]; e_l = ((post[:, :, None] - said) * did[..., None]).permute(0, 1, 3, 2)[..., None]; up = (part * e_l).sum(2) / ((part * part).sum((2, 4))[..., None] + 1e-3); lo = loud[:, :, N:].contiguous(); lo.scatter_add_(2, i.reshape(M, n, -1), (per(qui)[..., None, None] * up * WG ** .5).reshape(M, n, -1)); loud = torch.cat([loud[:, :, :N], lo.clamp_(0, 1)], 2)
        elif some:
            les = torch.where(tau > 0, torch.einsum('mng,mngqc,mngc->mnq', tr_, Sb, pb) + said, post); MB, mn = common(MB, 1, G2[..., None] * did, les, did); up = lay(A3, D3, U3, cw, G2[..., None] * did, les - mn)
            if hers: Sb = Sb - (up[:, :, None, :, None] * pb[..., None, :])
        if some and SPLIT: qb = 3 ** .5 * (torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, Sb, askb) + torch.einsum('mng,mnkgq->mnkq', tr_, sayg(A3, cr, loud[:, :, N:])))
        else: qb = torch.einsum('mng,mngqc,mnkgc->mnkq', tr_, Sb, askb * 3 ** .5) + ((b3[:, :, None] * says(A3, D3, U3, cr, per, loud[:, :, N:]) + MB[:, :, 1, 0][:, :, None]) * 3 ** .5 if some else 0.); bel = torch.cat([b2, b3], 2) if some else bel
        head_ = lin(p, 'ctx', torch.cat([h, sound], 2))[:, :, None] + p['see.bias'][:, None, None]; rd_ = ein(q2, p['read2.weight']) + ein(qb, p['bank.read']); t = torch.cat([ein(look, p['see.weight']) + p['where'][:, None] + head_ + ein(q, p['read.weight']) + rd_[:, :, :K], head_ + p['rest.where'][:, None, None] + rd_[:, :, K:]], 2)
        t = ein(torch.tanh(t), p['thing.1.weight']) + p['thing.1.bias'][:, None, None]; L0 = p['hand.prior'].view(M, 1, Ac, Ac).softmax(3); dv = dv * p['hand.pace'][:, 1].sigmoid()[:, None, None, None]; act_, end_ = felt[..., DD + Ac:DD + 2 * Ac, None], felt[..., None, DD:DD + Ac]; dv = dv + p['hand.pace'][:, 0].sigmoid().view(M, 1, 1, 1) * act_ * (end_ - L0 - dv); t = torch.einsum('mnae,mneo->mnao', L0 + dv, t)
        o = lin(p, 'act.2', torch.tanh(lin(p, 'act.0', h))).view(M, n, Ac, 2) + t; w1 = o[..., 0]; w1 = w1 - w1.mean(2, keepdim=True); w1 = w1 / (1 + (w1 * w1).sum(2, keepdim=True) / J.FIRM ** 2).sqrt() if J.FIRM else w1
        return w1, lin(p, 'val', h)[..., 0], o[..., 1], (h, torch.cat([F1, F2], 2), torch.cat([look.flatten(2), lampl, sound, felt], 2), led, Sb, Lr, A2, D2, U2, A3, D3, U3, bel, MB, loud, pl_, dv)
    @torch.no_grad()
    def night(st, who=None):      # who: M n, which infants sleep now (all, if not told)
        h, SS, last, led, Sb, Lr, A2, D2, U2, A3, D3, U3, bel, MB, loud, pl_, dv = st; M, n = h.shape[:2]; B = M // S; per = lambda v: v.repeat_interleave(B)[:, None].expand(M, n); z = per(empt) if who is None else per(empt) * who.float(); aw = 1 - z; SS = torch.cat([SS[:, :, :Q], SS[:, :, Q:] * aw[..., None, None]], 2); Sb = Sb * aw[..., None, None, None]; Lr = Lr * aw[..., None]
        if some:
            t = (per(on_ * lam) * z)[..., None, None]; y = z[..., None]
            A2, A3 = A2 + t * D2, A3 + t * D3; D2, D3 = D2 * aw[..., None, None], D3 * aw[..., None, None]; U2, U3 = (torch.cat([U[:, :, :N] + y * U[:, :, N:], U[:, :, N:] * (1 - y)], 2) for U in (U2, U3))
        return h, SS, last, led, Sb, Lr, A2, D2, U2, A3, D3, U3, torch.where(z[..., None] > 0, 1., bel), torch.stack([MB[:, :, :, 0] + z[..., None, None] * MB[:, :, :, 1], MB[:, :, :, 1] * aw[..., None, None], MB[:, :, :, 2]], 3), torch.where(z[..., None] > 0, 1., loud) if quiets else loud, pl_, dv
    J.tap = J.heard = None; J.fresh, J.beat, J.night, J.arms, J.beat_old, J.fresh_old = fresh, beat, night, ar, beat0, fresh0; return ar
