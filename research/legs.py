"""Gate 8 (12-25): a brain reared in the nursery, its weights untouched, is put into the old line's three-dimensional room.
EYE (given, as colour, place and size are born with): every coloured patch is known by its hue; things seen in this life are kept apart by hue (three at most) and named to the brain in the order first seen.
BRAIN (reared in the nursery, frozen): thinks when the hand has met something, when a new thing is seen, or after 60 beats without either: it hears how full it is and what its last touch did, and wishes for one of the things, or for none.
LEGS (new, blank): a small net sees where the wished thing and where other things stand in its view, how large, its own neck, touches and last act; picks one of nine pushes a beat.  Reared from the change of its own wholeness alone: nobody tells it to reach what is wished.
python body/legs.py rear BRAIN:GIFTS SEED LIVES      python body/legs.py judge SHEET N BRAIN:GIFTS SEED ..   |  judge SHEET N X0"""
import sys, os, math, time; ARG = sys.argv[1:]; NET = os.environ.get('NET', 'fast4'); sys.path[:0] = [NET, '.', 'body']; sys.argv = sys.argv[:1] + ['-']
import torch, numpy as np; from torch import nn; from torch.nn import functional as F
import plain_5 as J, infant2 as I
DEV, K, D, A = I.DEV, 3, 8, 4; TUNE = torch.arange(8, device=DEV) * 2 * math.pi / 8; COLS = 16
def hue(rgb): m = rgb - rgb.mean(-1, keepdim=True); x = m[..., 0] - .5 * m[..., 1] - .5 * m[..., 2]; y = .75 ** .5 * (m[..., 1] - m[..., 2]); s = (x * x + y * y).sqrt(); return torch.stack([x, y], -1) / s.clamp(min=1e-6)[..., None], s / rgb.amax(-1).clamp(min=1e-3)
def cells(h): c = torch.exp(4 * (h[..., :1] * TUNE.cos() + h[..., 1:] * TUNE.sin() - 1)); return F.normalize(c - c.mean(-1, keepdim=True), dim=-1)      # eight hue cells: the look the brain is shown, length one as in the nursery
class Being:
    def __init__(s, p, op, legs, n, wipe=False, seed=0):
        s.p, s.op, s.legs, s.n, s.wipe, s.i = p, op, legs, n, wipe, torch.arange(n, device=DEV); s.M = len(p['where']); s.per = n // s.M; s.st = J.fresh(s.M, s.per, opts=op); s.hues = torch.zeros(n, K, 2, device=DEV); s.know = torch.zeros(n, K, dtype=torch.bool, device=DEV); s.felt = torch.zeros(n, 17, device=DEV); s.wish = torch.full((n,), K, device=DEV); s.since = torch.zeros(n, device=DEV); s.act_ = torch.zeros(n, 9, device=DEV); s.need = torch.zeros(n, dtype=torch.bool, device=DEV); s.focus = s.wish.clone(); s.g = torch.Generator(device=DEV).manual_seed(seed); s.thoughts = torch.zeros(n, device=DEV)
    def see(s, pic, store, body):
        x = pic.permute(0, 2, 3, 1); h, sat = hue(x); on = (sat > .18) & (x.amax(-1) > .2)      # sky, ground and walls are nearly grey
        col = on.float().sum(1); hm = (h * on[..., None]).sum(1); hm = F.normalize(hm, dim=-1)      # each of 64 columns: how tall the coloured patch, and its hue
        for _ in range(1):      # the tallest patch near the middle of the view: is it a thing not met yet
            c = 20 + col[:, 20:44].argmax(1); tall = col[s.i, c] >= 4; hc = hm[s.i, c]; sim = (s.hues * hc[:, None]).sum(2) * s.know; best, j = sim.max(1); new = tall & (best < .94) & ~s.know.all(1); slot = s.know.sum(1).clamp(max=K - 1); s.hues[s.i[new], slot[new]] = hc[new]; s.know[s.i[new], slot[new]] = True; s.need |= new
        near = (s.hues[:, :, None] * hm[:, None]).sum(3).masked_fill(~s.know[:, :, None], -1); who = near.argmax(1); seen = (col >= 1) & (near.amax(1) > .9); s.view = torch.where(seen, who, K)
        s.need |= s.since >= 60
        t = s.need.nonzero()[:, 0]
        if len(t):      # the lives that think now, laid side by side for each brain (short rows filled up with copies that are thrown away)
            m = t // s.per; cnt = torch.bincount(m, minlength=s.M); start = cnt.cumsum(0) - cnt; pos = torch.arange(len(t), device=DEV) - start[m]; mx = int(cnt.max()); ix = torch.zeros(s.M, mx, dtype=torch.long, device=DEV); ix[m, pos] = t % s.per; mi = torch.arange(s.M, device=DEV)[:, None]; gl = ix + mi * s.per
            lk = cells(s.hues[gl]) * s.know[gl][..., None]; st = J.fresh(s.M, mx, opts=s.op) if s.wipe else tuple(q[mi, ix] for q in s.st); z = torch.zeros(s.M, mx, device=DEV)
            lg, _, _, st2 = J.beat(s.p, lk, store[gl], z, torch.zeros(s.M, mx, I.W, device=DEV), s.felt[gl], st, s.op); k = lg.argmax(2)[m, pos]; look = lk[m, pos]; k = torch.where((k < K) & ~s.know[t].gather(1, k.clamp(max=K - 1)[:, None])[:, 0], K, k); s.wish[t] = k; s.thoughts[t] += 1
            for q, v in zip(s.st, st2): q[m, t % s.per] = v[m, pos]
            s.since[t] = 0; s.felt[t] = J.felt_of(look, torch.full_like(k, K), torch.full_like(k, K), torch.zeros(len(t), device=DEV), torch.ones(len(t), device=DEV)); s.need[t] = False      # until the hand meets something, what was felt is a rest
        w = (s.view == s.wish[:, None]) & (s.wish < K)[:, None]; o = (s.view < K) & ~w; pool = lambda m: F.avg_pool1d((col / 40 * m)[:, None], 64 // COLS)[:, 0]
        s.since += 1; return torch.cat([pool(w) * 3, pool(o) * 3, w.any(1, keepdim=True) * 1., (s.wish < K)[:, None] * 1., store[:, None], body, s.act_], 1)
    def step(s, x, greedy=True): lg, v = (torch.cat(q) for q in zip(*[l(y) for l, y in zip(s.legs, x.split(s.per))])); lp = lg.log_softmax(1); a = lp.argmax(1) if greedy else torch.multinomial(lp.exp(), 1, generator=s.g)[:, 0]; s.act_ = F.one_hot(a, 9).float(); return a, lp[s.i, a], v
    def feel(s, a, hit, dr, col):      # hit: which of the room's things was met (-1 none); the being knows it only by its hue
        t = (hit >= 0).nonzero()[:, 0]
        if len(t):
            hc, _ = hue(col[t, hit[t]]); sim = (s.hues[t] * hc[:, None]).sum(2).masked_fill(~s.know[t], -1); best, j = sim.max(1); free = (best < .94) & ~s.know[t].all(1); slot = s.know[t].sum(1).clamp(max=K - 1); j = torch.where(free, slot, j); s.hues[t[free], j[free]] = hc[free]; s.know[t, j] = True
            look = cells(s.hues[t]) * s.know[t][..., None]; s.felt[t] = J.felt_of(look, j, j, dr[t], torch.ones(len(t), device=DEV)); s.need[t] = True
class Legs(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Sequential(nn.Linear(2 * COLS + 18, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 9)); s.v = nn.Sequential(nn.Linear(2 * COLS + 18, 128), nn.Tanh(), nn.Linear(128, 1)); s.a[-1].weight.data *= .01
    def forward(s, x): return s.a(x), s.v(x)[..., 0]
def rear(brains, op, seeds, lives, tag, B=2048, T=384, gam=.98, lam=.95):
    from room import Room
    M = len(seeds); N = M * B; legs = []; opts = []
    for s in seeds: torch.manual_seed(s); legs.append(Legs().to(DEV)); opts.append(torch.optim.Adam(legs[-1].parameters(), 1e-3))
    p = J.load(brains); U = lives // B; log = open(f'trial/legs_{tag}.log', 'a'); t0 = time.time()
    for u in range(1, U + 1):
        w = Room(N, seeds[0] * 1000 + u, dark=32, change=(64, 192)); w.harm = min(1., 3 * u / U); b = Being(p, op, legs, N, seed=seeds[0] * 1000 + u); Z = [[] for _ in range(6)]
        with torch.no_grad():
            for t in range(T):
                x = b.see(w.picture(), w.store, w.body()); a, lp, v = b.step(x, False); al = w.alive.float() * (t >= w.dark); r, hit, _ = w.step(a); b.feel(a, hit, r, w.col)
                for z, y in zip(Z, (x, a, lp, v, r * 10, al)): z.append(y)
            X, Ac, LP, V, R, M_ = map(torch.stack, Z); adv = torch.zeros_like(R); last = nv = torch.zeros(N, device=DEV)
            for t in reversed(range(T)): on = M_[t + 1] if t + 1 < T else torch.zeros(N, device=DEV); d = R[t] + gam * nv * on - V[t]; last = d + gam * lam * last * on; adv[t] = last; nv = V[t]
            ret = adv + V
        for m in range(M):
            c = slice(m * B, m * B + B); keep = M_[:, c].flatten().nonzero()[:, 0]; x_, a_, l_, d_, r_ = (y[:, c].flatten(0, 1)[keep] for y in (X, Ac, LP, adv, ret)); d_ = (d_ - d_.mean()) / (d_.std() + 1e-6)
            for q in opts[m].param_groups: q['lr'] = 1e-3 * (1 - .8 * u / U)
            for _ in range(5):
                for q in torch.randperm(len(x_), device=DEV).chunk(16):
                    lg, v = legs[m](x_[q]); lp = lg.log_softmax(1); k = (lp.gather(1, a_[q, None])[:, 0] - l_[q]).exp(); loss = -torch.min(k * d_[q], k.clamp(.8, 1.2) * d_[q]).mean() + .5 * (v - r_[q]).square().mean() + .003 * (lp.exp() * lp).sum(1).mean(); opts[m].zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(legs[m].parameters(), .5); opts[m].step()
        if u % 10 == 0 or u == U or u in (1, 3):
            f = lambda y: ' '.join('%.2f' % float(z) for z in y.view(M, B).float().mean(1)); s = f"{time.strftime('%H:%M')} legs {tag} {u}/{U} {u * B / 1000:.0f}k lives | alive at the end {f(w.alive)} | touches a life {f((R.abs() > .2).float().sum(0))} fed {f((R > .2).float().sum(0))} | thoughts {f(b.thoughts)} | {(time.time() - t0) / u:.1f} s"; print(s, flush=True); log.write(s + '\n'); log.flush()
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
