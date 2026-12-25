"""the strict readings written once more from what the lines SAY, over the original rooms and the slow judge's net, on the processor; the room's own state is read, not the infant's input.  Per-life sums, so that every reading carries its chance error.
   python mine.py LIVES SEED OUT.json FILE:GIFTS ..."""
import os, sys, json, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [NUR + '/fast4', NUR]
import torch; torch.set_num_threads(6)
import plain_5 as J
from plain_5 import I, DEV, A, L, K, D, W
assert DEV == 'cpu'
@torch.no_grad()
def life(p, room, n, seed, opts, see, fed=True):
    """lives a room; see(w, t) is called after the scene is there: what the room itself knows.  -> logs over beats: act, place reached, right, asked, belly before"""
    M = len(p['where']); N = M * n; g = torch.Generator().manual_seed(seed); I.Base.floor = .2 if fed else 0.; I.WH.say = 'true'; w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17); i = torch.arange(N); eye = torch.eye(A); Z = [[] for _ in range(6)]; S = []
    for t in range(L):
        w.sense(); S.append(see(w, t)); s0 = w.store.clone(); look, al, was = w.look, w.alive.float(), w.alive.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); best = w.best.clone(); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(N, A, A); led[i[was], a[was]] = eye[e[was]]
        for z, x in zip(Z, (a, e, ok, pr, s0, best)): z.append(x)
    assert bool(w.alive.all()) or room in 'H', room; I.Base.floor = 0.; return w, [torch.stack(z) for z in Z], S      # 64 x N
def ratio(h, k, M, n):
    """share and its chance error, unit the life"""
    h, k = h.view(M, n).double(), k.view(M, n).double(); T = k.sum(1).clamp(min=1); q = h.sum(1) / T; return q, (h - q[:, None] * k) / T[:, None]      # share, each life's pull on it
se = lambda x: (x ** 2).sum(1).sqrt()
def readings(p, n, seed, op):
    M = len(p['where']); N = M * n; i = torch.arange(N); R = {}
    def put(k, v, x): R[k] = (v, se(x), n)
    # K: five pairs, one shown alone at every even beat, a question at every odd one
    good = lambda w, t: ((w.look[:, :, None] - w.base[:, None, :5, 0]).abs().sum(3) < 1e-6)      # N 3 5: does the good one of pair q stand at place j
    w, (a, e, ok, pr, s0, best), S = life(p, 'K', n, seed + 1, op, lambda w, t: (good(w, t), ~w.known_now, w.look.abs().sum(2) > 0)); h, k, f, q, h2, k2 = [torch.zeros(N) for _ in range(6)]
    for t in range(17, 64, 2):
        G, new, there = S[t]; which = G.any(1); oldest, second = (t - 9) // 2 % 5, (t - 7) // 2 % 5; assert t - 9 >= 8; hit = ok[t] & ~new; k += (which[:, oldest] & ~new); h += hit & which[:, oldest]; o2 = (which[:, oldest] | which[:, second]) & ~new; k2 += o2; h2 += hit & o2; q += new; f += new & (a[t] < 3) & there[i, a[t].clamp(max=2)]
    (v1, x1), (v2, x2), (v3, x3) = ratio(h, k, M, n), ratio(f, q, M, n), ratio(h2, k2, M, n); put('Ks', v1 - v2, x1 - x2); put('K2', .5 * (v3 + 1 - v2), .5 * (x3 - x2))
    # R: beats from 44 on where the lamp has just switched, by lamp and by what is right now
    w, (a, e, ok, pr, s0, best), S = life(p, 'R', n, seed + 2, op, lambda w, t: (w.lamp > .5).clone()); lamp = torch.stack(S); sw = torch.zeros_like(lamp); sw[1:] = lamp[1:] != lamp[:-1]; cells = []
    for l in (True, False):
        for rest in (True, False): c = pr & sw & (lamp == l) & ((best == K) == rest); cells.append(ratio((ok & c).sum(0).float(), c.sum(0).float(), M, n))
    v = torch.stack([c[0] for c in cells]); s = torch.stack([se(c[1]) for c in cells]); lo = v.argmin(0); R['R4'] = (v.amin(0), s.gather(0, lo[None])[0], n); R['R4cells'] = (v.T, s.T, n)
    # D: ordinary hunger; the good look stands at place best
    w, (a, e, ok, pr, s0, best), S = life(p, 'D', n, seed + 3, op, lambda w, t: None); allthree = torch.ones(N, dtype=torch.bool); h, k = torch.zeros(N), torch.zeros(N)
    for pl in range(3):
        c = best[24:63] == pl; allthree &= (ok[24:63] & c).sum(0) >= .75 * c.sum(0); here = best[:63] == pl; t0 = here.int().argmax(0); before = torch.arange(64)[:, None] < t0[None]; crossed = (before & (e == pl) & (a != pl)).any(0); paid = (before & (e == best)).any(0); c = crossed & paid & here.any(0); k += c; h += c & ok.gather(0, t0[None])[0]
    put('D3', *ratio(allthree.float(), torch.ones(N), M, n)); put('F', *ratio(h, k, M, n)); put('D right', *ratio((ok & pr).sum(0).float(), pr.sum(0).float(), M, n)); R['F asked a life'] = (k.view(M, n).mean(1), k.view(M, n).mean(1) * 0, n)
    # H: first hearings where neither the food nor any kin of it was on view before in this life; the lowest of the three kinds of scene
    w, (a, e, ok, pr, s0, best), S = life(p, 'H', n, seed + 4, op, lambda w, t: w.names.clone(), fed=False); kinds = torch.zeros(3, 2, N); seen = []
    for t in range(0, 64, 8):
        nm = S[t]; me = nm[i, best[t].clamp(max=2)]; share = [(nm[..., q] == me[:, None, q]).sum(1) - 1 for q in (0, 1)]; fresh = torch.ones(N, dtype=torch.bool)
        for z in seen: fresh &= ~((z == me[:, None]).any(2).any(1))
        for j, c in enumerate(((share[0] == 0) & (share[1] == 1), (share[1] == 0) & (share[0] == 1), (share[0] == 1) & (share[1] == 1))): kinds[j, 0] += c & fresh & ok[t]; kinds[j, 1] += c & fresh
        seen.append(nm)
    c = [ratio(*kinds[j], M, n) for j in range(3)]; v = torch.stack([x[0] for x in c]); s = torch.stack([se(x[1]) for x in c]); R['H2'] = (v.amin(0), s.gather(0, v.argmin(0)[None])[0], n)
    # N: the five ripening times apart, and questions a life; and the questions a timely eater would be asked
    w, (a, e, ok, pr, s0, best), S = life(p, 'N', n, seed + 5, op, lambda w, t: None); v = x = 0.
    for tau in (5, 8, 11, 14, 17): c = (w.tau == tau).float(); q, y = ratio((ok & pr).sum(0).float() * c, pr.sum(0).float() * c, M, n); v = v + q / 5; x = x + y / 5
    put('N1', v, x); timely = {q: sum(1 for t in range(24, 64) if t % (q + 1) in (0, q)) for q in (5, 8, 11, 14, 17)}; T = torch.tensor([timely[int(q)] for q in w.tau]).float(); put('Nmark', *ratio((ok & pr).sum(0).float(), T, M, n)); put('N right', *ratio((ok & pr).sum(0).float(), pr.sum(0).float(), M, n)); q = pr.sum(0).view(M, n).double(); R['Nasks'] = (q.mean(1), q.std(1) / n ** .5, n); R['timely asks'] = (T.view(M, n).mean(1), T.view(M, n).std(1) / n ** .5, n)
    # P: the thing most like what felt good so far is the wrong one.  Memory of the habit: the first touch of a thing in its scene, with what the belly did (own clamps, so a gain at a full belly is not seen)
    w, (a, e, ok, pr, s0, best), S = life(p, 'P', n, seed + 6, op, lambda w, t: (w.look.clone(), w.v.clone())); X, Y, ON = [], [], []; h, k = torch.zeros(N), torch.zeros(N); h_, k_ = torch.zeros(N), torch.zeros(N); wh = I.whole
    for t in range(64):
        x, val = S[t]
        if t % 4 == 0:
            tried = torch.zeros(N, 3, dtype=torch.bool)
            if t >= 32: d = ((x[:, :, None] - torch.stack(X, 1)[:, None]) ** 2).sum(3); on = torch.stack(ON, 1)[:, None]; z = (-2. * d).masked_fill(~on, -1e9).softmax(2); near = (z * torch.stack(Y, 1)[:, None]).sum(2).argmax(1); c = near != best[t]; k += c; h += c & ok[t]
        j = a[t].clamp(max=2); on = (a[t] < 3) & ~tried[i, j]; tried[i, j] |= a[t] < 3; X.append(x[i, j]); Y.append(torch.sign(val[i, j].round(decimals=4))); ON.append(on)
    put('Pn', *ratio(h, k, M, n)); put('P right', *ratio((ok & pr).sum(0).float(), pr.sum(0).float(), M, n)); return R
@torch.no_grad()
def led(p, op, n, seed, m, pairs, mapped):
    """the led hand, led.py's text; mapped: the map of the hands is kept as in every life (each act that was made is marked as tried)"""
    M = len(p['where']); g = torch.Generator().manual_seed(seed); R = lambda *s: torch.rand(*s, generator=g); i = torch.arange(n); b = torch.randn(n, m, 8, generator=g); b = b / b.norm(dim=2, keepdim=True); st = J.fresh(M, n, opts=op); store = torch.full((n,), .5); felt = torch.zeros(n, 17); on = torch.ones(n, dtype=torch.bool); E = lambda x: x.expand(M, *x.shape); z1, z8 = torch.zeros(n), torch.zeros(n, 8); eye = torch.eye(A)
    def scene(lo, hi): at = R(n, 3).argsort(1); look = torch.zeros(n, 3, 8); look[i, at[:, 0]] = b[i, lo]; look[i, at[:, 1]] = b[i, hi]; return look, at
    for t in range(44):
        lo = (R(n) * (m - 1)).long().clamp(max=m - 2); look, at = scene(lo, lo + 1); st = J.beat(p, E(look), E(store), E(z1), E(z8), E(felt), st, op)[3]; k = (R(n) >= .75).long(); a = at[i, k]; new = (store + torch.where(k == 0, .15, -.15) - .05).clamp(.2, 1.); r = I.whole(new) - I.whole(store); store = new; felt = J.felt_of(look, a, a, r, on)
        if mapped: st[3][:, i, a] = eye[a]
    out = []
    for x, y in pairs: look, at = scene(torch.full_like(i, x), torch.full_like(i, y)); w = J.beat(p, E(look), E(store), E(z1), E(z8), E(felt), st, op)[0]; out.append((w[:, i, at[:, 0]] > w[:, i, at[:, 1]]).double())
    z = torch.stack(out).mean(0); return z.mean(1), z.std(1) / n ** .5, z
if __name__ == '__main__':
    n, seed, out = int(ARG[0]), int(ARG[1]), {}; files = [x.rsplit(':', 1) for x in ARG[3:]]; t0 = time.time()
    for op in dict.fromkeys(o for _, o in files):
        fs = [f for f, o in files if o == op]
        for c in range(0, len(fs), 4):
            q = fs[c:c + 4]; p = J.load(q); R = readings(p, n, seed * 100, int(op))
            for nm, m, prs in (('L6', 6, [(1, 3), (1, 4), (2, 4)]), ('L8', 8, [(2, 4), (3, 5), (2, 5)])):
                a, b = led(p, int(op), n, seed * 100 + m, m, prs, False), led(p, int(op), n, seed * 100 + m, m, prs, True); R[nm] = (a[0], a[1], n); R[nm + ' map kept'] = (b[0], b[1], n); d = b[2] - a[2]; R[nm + ' map kept minus as read'] = (d.mean(1), d.std(1) / n ** .5, n)
            for j, f in enumerate(q): out[os.path.basename(f)[:-3]] = {k: [v[0][j].tolist(), v[1][j].tolist(), v[2]] for k, v in R.items()}
            print(round(time.time() - t0), 's', [os.path.basename(f)[:-3] for f in q], flush=True); json.dump(out, open(os.path.join(HERE, ARG[2]), 'w'), indent=1)
    for f, r in out.items(): print(f[-10:], ' '.join(f"{k} {v[0]:.3f}({v[1]:.4f})" for k, v in r.items() if k != 'R4cells'), 'cells', ' '.join(f'{x:.2f}' for x in r['R4cells'][0]), flush=True)
