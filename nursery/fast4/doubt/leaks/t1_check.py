# (3) are the rules of 08:15 and 09:36 what is computed?  Three brains against each other in double precision on the same recorded lives: the card's record, plain_5.beat, and a third one written here from the words of SECONDS.md alone.
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR, NUR + '/fast4']; sys.argv = sys.argv[:1]; os.chdir(NUR)
import torch, plain_5 as PL; torch.set_num_threads(6)
Z = torch.load('tmp/g3doubt/leaks/t1.pt'); kinds, bs, op = Z['kinds'].view(4, -1), Z['bs'], Z['op']; dbl = torch.double
whole = lambda s: 1 - (1 - s) ** 2
FIRM = 4.3; H, Q, P, K, D, W, A = 176, 12, 24, 3, 8, 8, 4


class Mine:
    """the brain from the words of the rule sheet (05:30, 08:15, 09:36) and README's table of gifts; the wires' names are those of the files"""
    def __init__(s, sd, gifts):
        s.p = {k: v.to(dbl) for k, v in sd.items()}; s.g = gifts; s.unsure, s.rest, s.aon = bool(gifts & 8), bool(gifts & 1024), bool(gifts & 262144); assert gifts & 1 and gifts & 256 and gifts & 2048 and gifts & 524288 and gifts & 1048576
    def born(s, n): s.h = torch.zeros(n, H, dtype=dbl); s.S1 = torch.zeros(n, Q, P, dtype=dbl); s.S2 = torch.zeros(n, Q, P, dtype=dbl); s.map = torch.arange(A).expand(n, A).clone(); s.tried = torch.zeros(n, A, dtype=torch.bool) if s.unsure else torch.ones(n, A, dtype=torch.bool); s.prev = None
    def look(s, x, e):
        """x: n x 51 (three looks, sound, belly, lamp, felt: look 8, place 4, act 4, feeling 1); e: seconds gone by since the look before, n"""
        p, n = s.p, len(x); things = x[:, :24].view(n, 3, 8); sound, lamp, felt = x[:, 24:32], x[:, 33:34], x[:, 34:51]; e = e[:, None]
        wi, wh, bi, bh = p['cell.weight_ih_l0'], p['cell.weight_hh_l0'], p['cell.bias_ih_l0'], p['cell.bias_hh_l0']; xi, hi = x @ wi.T + bi, s.h @ wh.T + bh
        r = torch.sigmoid(xi[:, :H] + hi[:, :H]); z = torch.sigmoid(xi[:, H:2 * H] + hi[:, H:2 * H]); c = torch.tanh(xi[:, 2 * H:] + r * hi[:, 2 * H:])
        o = 1 - z; counts = e + (1 - e).clamp(min=0) * o ** 2 if s.aon else e.expand(n, H)
        h = c + z ** counts * (s.h - c)      # stays; the core has one version, the one that stays (gift 1048576)
        g, k = torch.sigmoid(h @ p['gate.weight'].T + p['gate.bias']).unbind(1); content = torch.tanh(h @ p['post.weight'].T + p['post.bias'])
        key1 = torch.tanh(torch.cat([h, x], 1) @ p['pre.weight'].T + p['pre.bias']) / P ** .5
        place = felt[:, 8:11]; touched = place.sum(1, keepdim=True); rested = felt[:, 11:12] if s.rest else torch.zeros(n, 1, dtype=dbl); did = touched + rested
        if s.prev is None: others, plamp, psound = torch.zeros(n, 8, dtype=dbl), torch.zeros(n, 1, dtype=dbl), torch.zeros(n, 8, dtype=dbl)
        else: things0, plamp, psound = s.prev; others = (things0 * (1 - place)[:, :, None]).sum(1)
        env = torch.cat([others * did, place, plamp * did, psound * did], 1)
        key2 = torch.tanh(felt[:, :8] @ p['eye2.weight'].T + (rested * p['rest.key'] if s.rest else 0.) + env @ p['wide.weight'].T) / P ** .5
        short = (e < 1)[:, :, None]; e_ = e[:, :, None]; out = []
        for S, key in ((s.S1, key1), (s.S2, key2)):
            err = content - (S @ key[:, :, None])[:, :, 0]; w = err[:, :, None] * key[:, None, :]; kk, gg = k[:, None, None], g[:, None, None]
            stays = S * kk ** e_ + 2 * (1 - (1 - gg) ** e_) * w; thought = torch.where(short, S * kk + 2 * gg * w, stays); out.append((stays, thought))
        (s.S1, T1), (s.S2, T2) = out
        ask1 = things @ p['look.weight'].T; q1 = ask1 @ T1.transpose(1, 2); eye = torch.eye(3, dtype=dbl); amb = torch.cat([lamp, sound], 1)
        ask2 = torch.stack([torch.tanh(things[:, j] @ p['eye2.weight'].T + torch.cat([things.sum(1) - things[:, j], eye[j].expand(n, 3), amb], 1) @ p['wide.weight'].T) for j in range(3)] + ([torch.tanh(p['rest.key'] + torch.cat([things.sum(1), torch.zeros(n, 3, dtype=dbl), amb], 1) @ p['wide.weight'].T)] if s.rest else []), 1); q2 = ask2 @ T2.transpose(1, 2)
        ctx = torch.cat([h, sound], 1) @ p['ctx.weight'].T + p['see.bias']; cells = things @ p['see.weight'].T + p['where'] + ctx[:, None] + q1 @ p['read.weight'].T + q2[:, :3] @ p['read2.weight'].T
        if s.rest: cells = torch.cat([cells, (ctx + p['rest.where'] + q2[:, 3] @ p['read2.weight'].T)[:, None]], 1)
        t = (torch.tanh(cells) @ p['thing.1.weight'][0] + p['thing.1.bias'][0]); t = t if s.rest else torch.cat([t, torch.zeros(n, 1, dtype=dbl)], 1)
        w = torch.where(s.tried, t.gather(1, s.map), .7 * t + .1 * (t.sum(1, keepdim=True) - t))      # an act not tried yet carries .7 of the wish of its birth place and .1 of each other end
        own = (torch.tanh(h @ p['act.0.weight'].T + p['act.0.bias']) @ p['act.2.weight'].T + p['act.2.bias']).view(n, 4, 2)[..., 0]; w = w + own; w = w - w.mean(1, keepdim=True); w = w / (1 + (w ** 2).sum(1, keepdim=True) / FIRM ** 2).sqrt(); s.prev = (things, lamp, sound); s.h = h
        return w, (h @ p['val.weight'].T + p['val.bias'])[:, 0]
    def did(s, a, e, alive): i = torch.arange(len(a))[alive]; s.map[i, a[alive]] = e[alive]; s.tried[i, a[alive]] = True


files = [f'out/snap/tp_ADGHKNPR_{b}_u600.pt' for b in bs]
for tag, (X, a, LP, V, R, mk, end, hand, DT, FE) in Z['out'].items():
    M, T, n = a.shape; al = (mk & 1) > 0; lived = al; w0, w1 = whole(X[:, :-1, :, 32].double()), whole(X[:, 1:, :, 32].double())
    # lives at uneven looks end by the clock: marks are nought afterwards
    seen = al[:, 1:]; said = X[:, 1:, :, 50].double(); by = 10 * (w1 - w0) / DT[:, :-1].double(); d = torch.where(al[:, :-1] & seen, (said - by).abs(), 0.); isN = (kinds == 5)[:, None].expand(M, T - 1, n); bite = isN & ((X[:, 1:, :, 32] - X[:, :-1, :, 32]) > .05) & al[:, :-1] & seen
    print(f'{tag:7s} felt against (change of wholeness / seconds) x 10: largest difference {float(d.max()):.1e} over {int((al[:, :-1] & seen).sum())} looks, on the {int(bite.sum())} bites of room N {float((d * bite).max()):.1e}', flush=True)
    for m in range(M):
        sd = torch.load(files[m], weights_only=True); ps = {k: v[None].double() for k, v in sd.items()}
        for k, z in (('after.weight', (P, 24)), ('gain.weight', (128, H)), ('rest.key', (P,)), ('rest.where', (128,))): ps.setdefault(k, torch.zeros(1, *z, dtype=dbl))
        o_ = int(op[m]); st = PL.fresh(1, n, dbl, o_); me = Mine(sd, o_); me.born(n); el = torch.ones(1, n, dtype=dbl); worst = [0.] * 6; flips = [0, 0]; cnt = 0
        for t in range(T):
            x = X[m, t].double(); live = al[m, t]; x = torch.where(live[:, None], x, 0.)
            if not bool(live.any()): break
            lg, val, _, st = PL.beat(ps, x[None, :, :24].view(1, n, 3, 8), x[None, :, 32], x[None, :, 33], x[None, :, 24:32], x[None, :, 34:], st, o_, el); w2, v2 = me.look(x, el[0]); aa = torch.where(live, a[m, t].long(), 0); i = torch.arange(n)
            lp1, lp2 = lg[0].log_softmax(1)[i, aa], w2.log_softmax(1)[i, aa]; rec = torch.where(live, LP[m, t].double(), 0.); vr = torch.where(live, V[m, t].double(), 0.)
            f = lambda q: float(torch.where(live, q.abs(), 0.).max()); worst[0] = max(worst[0], f(lp1 - rec)); worst[1] = max(worst[1], f(lp2 - rec)); worst[2] = max(worst[2], f(lp1 - lp2)); worst[3] = max(worst[3], f(val[0] - vr)); worst[4] = max(worst[4], f(v2 - vr)); worst[5] = max(worst[5], f(st[0][0].sub(me.h).abs().amax(1))); cnt += int(live.sum())
            if tag != 'reared': flips[0] += int(((lg[0].argmax(1) != aa) & live).sum()); flips[1] += int(((w2.argmax(1) != aa) & live).sum())
            if t + 1 < T:
                e = torch.where(live[:, None], X[m, t + 1, :, 42:46], 0.).argmax(1); led = st[3].clone(); led[0, i[live], aa[live]] = torch.eye(4, dtype=dbl)[e[live]]; st = (st[0], st[1], st[2], led); me.did(aa, e, live)
            el = torch.where(live, DT[m, t].double(), 1.)[None]
        print(f'   infant {bs[m]} gifts {o_}: {cnt} looks | log chance of the act taken: plain_5 - card {worst[0]:.1e}, mine - card {worst[1]:.1e}, plain_5 - mine {worst[2]:.1e} | worth {worst[3]:.1e} {worst[4]:.1e} | core plain_5 - mine {worst[5]:.1e} | other act chosen {flips}', flush=True)
