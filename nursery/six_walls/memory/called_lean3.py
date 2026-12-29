"""(12-30 05:50, seat 기억; no card; after called_lean2.py, whose file it reads) Foretell without living: what does a day of each kind do to coming-when-called, and which of the three lessons does it (the surprise of an act, how good life is thought to be, what a touch is thought to feel like)?  Asked for by the lead, to be laid beside his c4 (at home only: as it is / no lesson of feeling / gone through again from the memory of then / both ; both with a quarter outside).
The birth brain lives N lives of four minutes from the child's own memory: at home only ; one minute in four outside ; only in new rooms.  The brain is held still ; the push of each lesson over the last two minutes is taken life by life, and summed.  In a day the links go, to the first order, W * (sum of the pushes) in the axes of the turned rule.  As long as the ways really gone (c1).  Then: how does that move the leaning at a call, through the looks before it.
cold: the looks are gone through again from an empty memory, as the engine does it (there 256 looks of warming, here 128) ; warm: from the memory she had then.      python called_lean3.py LIVES"""
import os, sys, time, torch; N = int(sys.argv[1]); ME = 'WORK/memory_seat/'; LH = 'WORK/life_home'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', LH + '/rooms']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, home_room as H, home_more, home_ways, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft, nights; torch.set_num_threads(2); t0 = time.time(); OP = 1901858568; W_ = 128
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); NM = torch.load(ME + 'shapes.pt', map_location='cpu')['names']; NL = max(b for _, a, b, _ in NM); P0 = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); OFF = {k: (a, b, z) for k, a, b, z in NM if k in P0}; rest = {k: v for k, v in P0.items() if k not in OFF}
flat = lambda p: torch.cat([p[k].reshape(len(p[k]), -1).float() if k in p else torch.zeros(1, b - a) for k, a, b, z in NM], 1); named = lambda x: {**{k: v.expand(len(x), *v.shape[1:]) for k, v in rest.items()}, **{k: x[:, a:b].reshape(len(x), *z) for k, (a, b, z) in OFF.items()}}; th0 = flat(P0)
def step(p, x, st): return J.beat(p, x[..., :24].reshape(*x.shape[:2], 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP)
def row(w, felt): z = lambda k, *d: getattr(w, k).float() if torch.is_tensor(getattr(w, k)) else torch.zeros(len(felt), *d); return torch.cat([w.look.flatten(1).float(), z('sound', 8), w.store.float()[:, None], z('lamp')[:, None], felt], 1)
CHILD = 'yIL892ADGHKNPRJm'
@torch.no_grad()
def live(kind, seed):      # -> looks, acts, reward, savour, worth, chances: four visits of 64 looks
    g = torch.Generator().manual_seed(seed); p = named(th0); st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']); felt = Z['felt'].repeat(N, 1); hw = I.WORLDS['^'](N, torch.Generator().manual_seed(seed + 1), True); hw.floor, hw.harm, hw.NAP = .2, 1., 0; hw.role, hw.o, hw.store = (Z[x].repeat(N, *[1] * (Z[x].dim() - 1)) for x in ('role', 'o', 'store')); hw.store = hw.store.float(); hw.mean = Z['mean'][None].repeat(N, 1, 1); hw.heard = torch.tensor(Z['heard'])[None].repeat(N, 1); rec = []; st0 = st
    for v in range(4):
        where = ['home' if kind == 'home' or (kind == 'mixed' and (i + v) % 4) else CHILD[(i * 5 + v) % 16] if kind == 'mixed' else 'kprw'[(i + v) % 4] for i in range(N)]; ws = []; ih = torch.tensor([x == 'home' for x in where])
        for k in sorted(set(where) - {'home'}): ix = torch.tensor([i for i, x in enumerate(where) if x == k]); w = I.WORLDS[k](len(ix), torch.Generator().manual_seed(seed + 10 * v + ord(k)), False); w.floor, w.harm, w.room, w.wide = .2, 1., k, 1; w.store = hw.store[ix].clone(); ws.append((ix, w))
        for t in range(64):
            hw.sense(); x = row(hw, felt); al = hw.alive.float().clone(); lk = hw.look.float().clone()
            for ix, w in ws: w.sense(); x[ix] = row(w, felt[ix]); al[ix] = w.alive.float(); lk[ix] = w.look.float()
            lg, val, fo, st = step(p, x[None], st); lp = lg.reshape(N, 4).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]
            was = {k: q.clone() for k, q in hw.__dict__.items() if torch.is_tensor(q)}; r, e, *_ = hw.step(a); r, e, s = r.float().clone(), e.clone(), hw.savour.float().clone()
            for k, q in was.items():      # who is outside does not live at home meanwhile
                now = getattr(hw, k)
                if torch.is_tensor(now) and now.shape == q.shape and now.shape[:1] == (N,): setattr(hw, k, torch.where(ih.view(N, *[1] * (now.dim() - 1)), now, q))
            for ix, w in ws: r_, e_, *_ = w.step(a[ix]); r[ix] = r_.float(); e[ix] = e_; s[ix] = (w.savour if hasattr(w, 'savour') else r_).float(); hw.store[ix] = w.store.float()
            felt = J.felt_of(lk, e, a, s, al); rec.append((x, a, r, s, val.reshape(N), lp))
    return [torch.stack(z) for z in zip(*rec)], st0
def lessons(rec, st0, cold, B=4):      # -> three x (lives x links): the mean downhill push of each lesson over the last two minutes
    X, a, r, s, v, lp = rec; T = len(X); last, nv, adv = 0., v[-1], torch.zeros_like(r)
    for t in reversed(range(T - 1)): d = r[t] * 10 + .95 * nv - v[t]; last = d + .95 * .95 * last; adv[t] = last; nv = v[t]
    ret = adv + v; al = adv[W_:-1]; raw = float(al.std()); ad = (adv - al.mean()) / max(raw, FLOOR); out = [[], [], []]; off = []
    for i in range(0, X.shape[1], B):
        n = X[:, i:i + B].shape[1]; leaf = th0.expand(n, -1).clone().requires_grad_(); p = named(leaf); st = J.fresh(n, 1, opts=OP) if cold else tuple(z[0, i:i + n][:, None].clone() for z in st0); L = [0., 0., 0.]
        for t in range(T - 1):
            lg, val, fo, st = step(p, X[t, i:i + B][:, None], st)
            if t >= W_: l = lg.reshape(n, 4).log_softmax(1).gather(1, a[t, i:i + B][:, None])[:, 0]; k_ = (l - lp[t, i:i + B].gather(1, a[t, i:i + B][:, None])[:, 0]).exp(); A_ = ad[t, i:i + B]; off.append(((k_ < .8) | (k_ > 1.2)).float().detach()); L[0] = L[0] - torch.min(k_ * A_, k_.clamp(.8, 1.2) * A_).sum(); L[1] = L[1] + .5 * ((val.reshape(n) - ret[t, i:i + B]) ** 2).sum(); L[2] = L[2] + ((fo.reshape(n, 4).gather(1, a[t, i:i + B][:, None])[:, 0] - s[t, i:i + B] * 10) ** 2).sum()
        for k in range(3): out[k].append(torch.autograd.grad(L[k], leaf, retain_graph=k < 2)[0] / (T - 1 - W_))
    return [torch.cat(z) for z in out], raw, float(torch.cat(off).mean())
C = torch.load(ME + 'kt/called_lean2.pt', map_location='cpu', weights_only=False); Gf, G0 = C['Gf'], C['G0']; way = C['D'].norm(dim=1); arms = C['arms']; T = nights.own(ME + 'axes_one5.pt', NM, 1, free=False); FLOOR = .545; q = lambda x: '%.2f' % float(x); res = {}; far = {'home': way[[i for i, a in enumerate(arms) if a.startswith('^/0')]].mean(), 'mixed': way[[i for i, a in enumerate(arms) if a.startswith('^/.25')]].mean(), 'new': way[[i for i, a in enumerate(arms) if a.startswith('kprw') and 'turn' in a]].mean()}; print('ways really gone in c1: ' + ' '.join(q(x) for x in way))
for kind in ('home', 'mixed', 'new'):
    rec, st0 = live(kind, 700)
    for cold in (True, False): G, raw, odd = lessons(rec, st0, cold); S = [g.mean(0) for g in G]; go = [T.turn(T.W * T.turn(s[None]), True)[0] for s in S]; res[kind, cold] = (S, go, raw); print(f'{kind:6s} {"from an empty memory" if cold else "from the memory of then":24s} surprise unscaled {raw:.3f} , looks whose act is a fifth more or less likely when gone through again {odd:.2f} | length of the mean push: surprise {q(S[0].norm())} worth {q(S[1].norm())} feeling {q(S[2].norm())} | of that one way: ' + ' '.join(q(s.norm() / g.norm(dim=1).mean()) for s, g in zip(S, G)) + ' | length of the way each would make (all three together = 1): ' + ' '.join(q(g.norm() / sum(go).norm()) for g in go) + f' | {time.time() - t0:.0f} s', flush=True)
print('foretold change of the leaning on the called thing, log-chance (mean at the first call, at the fifth | mean square at both), the way as long as the ways really gone in c1; without feeling: the same number of looks, so that much shorter')
for (kind, cold), (S, go, raw) in res.items(): scale = far[kind] / sum(go).norm(); show = lambda d: '%+.2f %+.2f | %.2f' % (float((G0 @ -(d * scale)).mean()), float((Gf @ -(d * scale)).mean()), float((torch.cat([G0, Gf]) @ (d * scale)).square().mean())); print(f'  {kind:6s} {"empty" if cold else "of then":8s} all three {show(sum(go))}   surprise {show(go[0])}   worth {show(go[1])}   feeling {show(go[2])}   WITHOUT feeling {show(go[0] + go[1])}', flush=True)
def kept(add, weight):      # the measure of childhood and these beside it (how her ACTS lean there), as `weight` kinds of sixteen
    T_ = nights.own(ME + 'axes_one5.pt', NM, 1, free=False)
    for k in add: [T_.take(g[None] / 64) for g in C['K'][k]]
    if add: T_.evening(torch.ones(1, dtype=torch.bool), weight, rooms=1)
    return T_
print('the same day under other guards, the same gain to the first order as under childhood alone (mean square at the first and the fifth call): all three lessons / without feeling'); own_ = 'her own home, called'
for name, add, weight in (('childhood alone', (), 0), ('and how her acts lean at her own home, as 4 kinds', (own_,), 4), ('.. as 16 kinds', (own_,), 16), ('and at the homes of nobody ($ and the one where food stays), as 4', ('$', '\u314e'), 4), ('.. as 16', ('$', '\u314e'), 16)):
    T_ = kept(add, weight); out = []
    for (kind, cold), (S, go, raw) in res.items():
        for s, old in ((sum(S), sum(go)), (S[0] + S[1], go[0] + go[1])): new = T_.turn(T_.W * T_.turn(s[None]), True)[0]; new = new * (s @ old) / (s @ new) * far[kind] / sum(go).norm(); out.append('%.2f' % float((torch.cat([G0, Gf]) @ new).square().mean()))
    print(f'  {name:66s} ' + '   '.join(f'{k}/{"empty" if c else "then"} {out[2 * i]}/{out[2 * i + 1]}' for i, (k, c) in enumerate(res)), flush=True)
print('do the ways really gone look like these (cosine in the measure of the rule): rows the copies of c1, columns ' + ' '.join(f'{k}/{"empty" if c else "then"}' for k, c in res)); W12 = T.W[0].sqrt().clamp(min=1e-12); see = lambda d: T.turn(d[None])[0] / W12 * (T.W[0] > 0)
for a, d in zip(arms, C['D']): e = see(d); print(f'  {a:30s} ' + ' '.join('%+.2f' % float(-(e @ see(sum(go))) / e.norm() / see(sum(go)).norm()) for S, go, raw in res.values()) + ' | feeling alone ' + ' '.join('%+.2f' % float(-(e @ see(go[2])) / e.norm() / see(go[2]).norm()) for S, go, raw in res.values()), flush=True)
torch.save(res, ME + 'kt/called_lean3.pt'); print('%.0f s' % (time.time() - t0))
