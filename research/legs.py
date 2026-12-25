"""Gate 8 (12-25): a brain reared in the nursery, its weights untouched, is put into the old line's three-dimensional room.
EYE (given, as colour, place and size are born with): every coloured patch is known by its hue; things seen in this life are kept apart by hue (three at most) and named to the brain in the order first seen.
BRAIN (reared in the nursery, frozen): thinks when the hand has met something, when a new thing is seen, and is asked again every 10 beats, from the same moment, until the hand meets something: it hears how full it is and what its last touch did, and wishes for one of the things, or for none.
LEGS (new, blank): a small net sees where the wished thing and where other things stand in its view, how large, its own neck, touches and last act; picks one of nine pushes a beat.  Reared from the change of its own wholeness; in childhood also from its own effect: that what the brain wished came into the hand.
python body/legs.py rear BRAIN:GIFTS SEED LIVES      python body/legs.py judge SHEET N BRAIN:GIFTS SEED ..   |  judge SHEET N X0"""
import sys, os, math, time; ARG = sys.argv[1:]; NET = os.environ.get('NET', 'fast4'); sys.path[:0] = [NET, '.', 'body']; sys.argv = sys.argv[:1] + ['-']
import torch, numpy as np; from torch import nn; from torch.nn import functional as F
import plain_5 as J, infant2 as I
DEV, K, D, A = I.DEV, 3, 8, 4; TUNE = torch.arange(8, device=DEV) * 2 * math.pi / 8; SAME = .99; COLS = 16; IN = 2 * COLS + 27
import avatar_world as _W, eye8; RAY = _W.O.COLS.to(DEV); YAW = _W.YAW_MAX      # where each of the 64 columns looks
def hue(rgb): m = rgb - rgb.mean(-1, keepdim=True); x = m[..., 0] - .5 * m[..., 1] - .5 * m[..., 2]; y = .75 ** .5 * (m[..., 1] - m[..., 2]); s = (x * x + y * y).sqrt(); return torch.stack([x, y], -1) / s.clamp(min=1e-6)[..., None], s / rgb.amax(-1).clamp(min=1e-3)
def cells(h): c = torch.exp(4 * (h[..., :1] * TUNE.cos() + h[..., 1:] * TUNE.sin() - 1)); return F.normalize(c - c.mean(-1, keepdim=True), dim=-1)      # eight hue cells: the look the brain is shown, length one as in the nursery
class Being:
    def __init__(s, p, op, legs, n, wipe=False, seed=0):
        s.p, s.op, s.legs, s.n, s.wipe, s.i = p, op, legs, n, wipe, torch.arange(n, device=DEV); s.M = len(p['where']); s.per = n // s.M; s.st = J.fresh(s.M, s.per, opts=op); s.was = tuple(q.clone() for q in s.st); s.hues = torch.zeros(n, K, 3, device=DEV); s.know = torch.zeros(n, K, dtype=torch.bool, device=DEV); s.felt = torch.zeros(n, 17, device=DEV); s.wish = torch.full((n,), K, device=DEV); s.since = torch.zeros(n, device=DEV); s.act_ = torch.zeros(n, 9, device=DEV); s.need = torch.zeros(n, dtype=torch.bool, device=DEV); s.focus = s.wish.clone(); s.g = torch.Generator(device=DEV).manual_seed(seed); s.thoughts = torch.zeros(n, device=DEV); s.side = torch.zeros(n, K + 1, device=DEV); s.last = torch.full((n,), -1, device=DEV); s.acc = torch.zeros(n, device=DEV); s.snd = torch.zeros(n, I.W, device=DEV); s.lmp = torch.zeros(n, device=DEV)      # what is heard, and whether somebody calls: silence unless a room speaks
    def see(s, pic, store, body):
        x = pic.permute(0, 2, 3, 1); h, sat = hue(x); on = (sat > .15) & (x.amax(-1) > .2); h = eye8.unit(x)      # sky, ground and walls are nearly grey
        col = on.float().sum(1); hm = (h * on[..., None]).sum(1); hm = F.normalize(hm, dim=-1)      # each of 64 columns: how tall the coloured patch, and its hue
        for _ in range(1):      # the tallest patch near the middle of the view: is it a thing not met yet
            c = 20 + col[:, 20:44].argmax(1); tall = col[s.i, c] >= 4; hc = hm[s.i, c]; sim = (s.hues * hc[:, None]).sum(2) * s.know; best, j = sim.max(1); new = tall & (best < SAME) & ~s.know.all(1); slot = s.know.sum(1).clamp(max=K - 1); s.hues[s.i[new], slot[new]] = hc[new]; s.know[s.i[new], slot[new]] = True; s.need |= new
        near = (s.hues[:, :, None] * hm[:, None]).sum(3).masked_fill(~s.know[:, :, None], -1); who = near.argmax(1); seen = (col >= 1) & (near.amax(1) > SAME - .01); s.view = torch.where(seen, who, K)
        s.need |= s.since >= 10
        t = s.need.nonzero()[:, 0]
        if len(t):      # the lives that think now, laid side by side for each brain (short rows filled up with copies that are thrown away)
            m = t // s.per; cnt = torch.bincount(m, minlength=s.M); start = cnt.cumsum(0) - cnt; pos = torch.arange(len(t), device=DEV) - start[m]; mx = int(cnt.max()); ix = torch.zeros(s.M, mx, dtype=torch.long, device=DEV); ix[m, pos] = t % s.per; mi = torch.arange(s.M, device=DEV)[:, None]; gl = ix + mi * s.per
            lk = eye8.look(s.hues[gl]) * s.know[gl][..., None]; st = J.fresh(s.M, mx, opts=s.op) if s.wipe else tuple(q[mi, ix] for q in s.was); z = torch.zeros(s.M, mx, device=DEV)
            lg, _, _, st2 = J.beat(s.p, lk, store[gl], s.lmp[gl], s.snd[gl], s.felt[gl], st, s.op); k = lg.argmax(2)[m, pos]; look = lk[m, pos]; k = torch.where((k < K) & ~s.know[t].gather(1, k.clamp(max=K - 1)[:, None])[:, 0], K, k); s.wish[t] = k; s.thoughts[t] += 1
            for q, v in zip(s.st, st2): q[m, t % s.per] = v[m, pos]
            s.since[t] = 0; s.need[t] = False      # one look of the brain lasts until the hand meets something: asked again meanwhile, it looks again from the same moment, with the belly as it is now
        w = (s.view == s.wish[:, None]) & (s.wish < K)[:, None]; o = (s.view < K) & ~w; pool = lambda m: F.avg_pool1d((col / 40 * m)[:, None], 64 // COLS)[:, 0]
        def spot(m): h_ = col * m; c = h_.argmax(1); on_ = m.any(1); b = body[:, 0] * YAW - RAY[c]; return torch.stack([on_ * 1., on_ * b, on_ * -RAY[c], on_ * h_[s.i, c] / 20], 1)      # place and size of a patch: which way from the trunk, which way from the gaze, how tall
        for j in range(K): q = s.view == j; c = (col * q).argmax(1); s.side[:, j] = torch.where(q.any(1), body[:, 0] * YAW - RAY[c], s.side[:, j])      # which way each thing was when last seen
        s.since += 1; return torch.cat([pool(w) * 3, pool(o) * 3, spot(w), spot(o), s.side.gather(1, s.wish[:, None]), w.any(1, keepdim=True) * 1., (s.wish < K)[:, None] * 1., store[:, None], body, s.act_], 1)
    def step(s, x, greedy=True): lg, v = (torch.cat(q) for q in zip(*[l(y) for l, y in zip(s.legs, x.split(s.per))])); lp = lg.log_softmax(1); a = lp.argmax(1) if greedy else torch.multinomial(lp.exp(), 1, generator=s.g)[:, 0]; s.act_ = F.one_hot(a, 9).float(); return a, lp[s.i, a], v
    def moment(s, t):      # somebody speaks while the hand is under way (12-26 02:05): the look before is over and is remembered, and what is heard now is a look of its own, in which nothing was met.  Before, the call was heard in place of that look, and the last thing's name was lost
        for q, v in zip(s.was, s.st): q[t // s.per, t % s.per] = v[t // s.per, t % s.per]
        look = eye8.look(s.hues[t]) * s.know[t][..., None]; s.felt[t] = J.felt_of(look, torch.full((len(t),), K, device=DEV), s.wish[t], s.acc[t], torch.ones(len(t), device=DEV)); s.acc[t] = 0.; s.need[t] = True
    def feel(s, a, hit, dr, col):      # hit: which of the room's things was met (-1 none); the being knows it only by its hue
        s.acc = s.acc + dr; t = (hit >= 0).nonzero()[:, 0]      # what a look felt like: all that happened to the belly since the hand last met something, hunger too, as in the nursery
        if len(t):
            hc = eye8.unit(col[t, hit[t]]); sim = (s.hues[t] * hc[:, None]).sum(2).masked_fill(~s.know[t], -1); best, j = sim.max(1); free = (best < SAME) & ~s.know[t].all(1); slot = s.know[t].sum(1).clamp(max=K - 1); j = torch.where(free, slot, j); s.hues[t[free], j[free]] = hc[free]; s.know[t, j] = True; s.last[t] = j
            for q, v in zip(s.was, s.st): q[t // s.per, t % s.per] = v[t // s.per, t % s.per]      # that look is over: it is remembered
            look = eye8.look(s.hues[t]) * s.know[t][..., None]; s.felt[t] = J.felt_of(look, j, j, s.acc[t], torch.ones(len(t), device=DEV)); s.acc[t] = 0.; s.need[t] = True
class Legs(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Sequential(nn.Linear(IN, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 9)); s.v = nn.Sequential(nn.Linear(IN, 128), nn.Tanh(), nn.Linear(128, 1)); s.a[-1].weight.data *= .01
    def forward(s, x): return s.a(x), s.v(x)[..., 0]
def rear(brains, op, seeds, lives, tag, B=2048, T=384, gam=.98, lam=.95, SEG=4):
    from room import Room
    M = len(seeds); N = M * B; legs = []; opts = []
    for s in seeds: torch.manual_seed(s); legs.append(Legs().to(DEV)); opts.append(torch.optim.Adam(legs[-1].parameters(), 1e-3))
    p = J.load(brains); U = lives // B; log = open(f'trial/legs_{tag}.log', 'a'); t0 = time.time()
    for u in range(1, U + 1):
        w = Room(N, seeds[0] * 1000 + u, dark=32, change=(0, 0) if u <= U // 3 else (64, 192)); joy = 1. if u <= 2 * U // 3 else 0.; b = Being(p, op, legs, N, seed=seeds[0] * 1000 + u); tc = fd = ws_ = 0.      # the first third of childhood: which thing feeds never changes within a life.  For two thirds of it, that what was wished comes into the hand is worth something by itself (own effect, allowed by the founder on 12-07); the last third is lived by its own wholeness alone
        for s in opts:
            for q in s.param_groups: q['lr'] = 1e-3 * (1 - .8 * u / U)
        with torch.no_grad():
            for t in range(w.dark): x = b.see(w.picture(), w.store, w.body()); a, _, _ = b.step(x, False); r, hit, _ = w.step(a); b.feel(a, hit, r, w.col)
        for part in range(SEG):      # learns four times in a life, from the stretch just lived
            Z = [[] for _ in range(6)]
            with torch.no_grad():
                for t in range((T - w.dark) // SEG):
                    x = b.see(w.picture(), w.store, w.body()); wished = b.wish.clone(); a, lp, v = b.step(x, False); al = w.alive.float(); r, hit, _ = w.step(a); b.feel(a, hit, r, w.col); g_ = (hit >= 0) * al; tc = tc + g_; fd = fd + (r > .02) * g_; got = (b.last == wished) * g_; ws_ = ws_ + got
                    for z, y in zip(Z, (x, a, lp, v, r * 10 + joy * got, al)): z.append(y)
                nv = torch.cat([l(y)[1] for l, y in zip(legs, b.see(w.picture(), w.store, w.body()).split(B))]) * w.alive.float(); b.since -= 1
                X, Ac, LP, V, R, M_ = map(torch.stack, Z); adv = torch.zeros_like(R); last = torch.zeros(N, device=DEV); on = w.alive.float()
                for t in reversed(range(len(R))): d = R[t] + gam * nv * on - V[t]; last = d + gam * lam * last * on; adv[t] = last; nv = V[t]; on = M_[t]
                ret = adv + V
            for m in range(M):
                c = slice(m * B, m * B + B); keep = M_[:, c].flatten().nonzero()[:, 0]
                if len(keep) < 512: continue
                x_, a_, l_, d_, r_ = (y[:, c].flatten(0, 1)[keep] for y in (X, Ac, LP, adv, ret)); d_ = (d_ - d_.mean()) / (d_.std() + 1e-6)
                for _ in range(4):
                    for q in torch.randperm(len(x_), device=DEV).chunk(6):
                        lg, v = legs[m](x_[q]); lp = lg.log_softmax(1); k = (lp.gather(1, a_[q, None])[:, 0] - l_[q]).exp(); loss = -torch.min(k * d_[q], k.clamp(.8, 1.2) * d_[q]).mean() + .5 * (v - r_[q]).square().mean() + .003 * (lp.exp() * lp).sum(1).mean(); opts[m].zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(legs[m].parameters(), .5); opts[m].step()
        if u % 10 == 0 or u == U or u in (1, 3):
            f = lambda y: ' '.join('%.2f' % float(z) for z in y.view(M, B).float().mean(1)); s = f"{time.strftime('%H:%M')} legs {tag} {u}/{U} {u * B / 1000:.0f}k lives | alive at the end {f(w.alive)} | touches a life {f(tc)} fed {f(fd)} on the wished thing {f(ws_)} | thoughts {f(b.thoughts)} | {(time.time() - t0) / u:.1f} s"; print(s, flush=True); log.write(s + '\n'); log.flush()
            for m, s in enumerate(seeds): torch.save(legs[m].state_dict(), f'out/legs_{tag}_{s}.pt')
if __name__ == '__main__' and ARG[0] == 'rear':      # rear TAG LIVES GIFTS SEED:BRAIN SEED:BRAIN ..
    q = [x.split(':', 1) for x in ARG[4:]]; rear([x[1] for x in q], int(ARG[3]), [int(x[0]) for x in q], int(ARG[2]), ARG[1])
@torch.no_grad()
def judge(sheet, n, brain, op, legsfile, wipe=False):      # the old line's own room and its own examination (E26-record-ceiling.py): 96 beats, seven changes of which thing feeds with 96 beats each, and a second room of 384 beats that never changes
    from grow9 import room; import pair10 as P
    l = Legs().to(DEV); l.load_state_dict(torch.load(legsfile, map_location=DEV)); p = J.load([brain]); out = []
    def go(w, b, T):
        rows = []
        for _ in range(T):
            a, _, _ = b.step(b.see(w.picture(), w.store, w.body())); al = w.alive.clone(); r, hit, _ = w.step(a); b.feel(a, hit, r, w.col); rows.append((r > .15) & al)
        return torch.stack(rows).any(0).float(), w.alive.float()
    w = room(n, sheet, 'color'); b = Being(p, op, [l], n, wipe); go(w, b, 96); re = []
    for j in range(7): P.change(w, 'color', sheet + 1000 + j); f, al = go(w, b, 96); re.append(f)
    w.pool.shutdown(); w2 = room(n, sheet + 5000, 'color'); b = Being(p, op, [l], n, wipe); _, fx = go(w2, b, 384); w2.pool.shutdown(); return torch.stack(re).mean().item(), al.mean().item(), fx.mean().item()
if __name__ == '__main__' and ARG[0] == 'judge':      # judge SHEET N GIFTS LEGSFILE:BRAIN ..
    print(f'sheet {ARG[1]}, {ARG[2]} lives | fed again after a change, of all lives | alive at the end of the seven changes | alive after 384 beats in a room that never changes', flush=True)
    for q in ARG[4:]:
        lf, br = q.split(':', 1)
        for wp in (False, True): r = judge(int(ARG[1]), int(ARG[2]), br, int(ARG[3]), lf, wp); print(f"{lf} {'memory wiped' if wp else 'whole       '} " + ' '.join('%.3f' % v for v in r), flush=True)
