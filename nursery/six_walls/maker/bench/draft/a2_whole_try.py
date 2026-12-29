GROWN, DICE, VISITS = 'body_try.pt', 5, 6
# THE WHOLE LINE, with true pictures and true arms, at the table where things stay: film scenes nobody met before (e2_), 17 words and 60 people never lived with, four births of the brain, bodies grown up at the table (GROWN) and now still.  Memory and belly go on from table to table; twins beside: memory emptied at every doorway, deaf, blind, no lamp at the call, another thing's name at the call; and lives that see with eight straight lines instead of the eye that learns.
# Lines written before (05:14, 05:35): right at a call above .45 and .10 above the deaf in all four births, else "it is joined" is taken back.  First visit and later visits are told apart.
import sys, os, time, importlib, numpy as np, torch
import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body; sys.path.append(body.HERE + '../eye'); import one_eye
if not os.path.exists(one_eye.HERE + 'one_eye.npz'): print('eight lines hold', round(one_eye.make(), 3), 'of what patches differ in', flush=True)
G_ = globals(); GROWN, DICE, VISITS = (G_.get(k, d) for k, d in (('GROWN', 'body_g1.pt'), ('DICE', 5), ('VISITS', 6))); BIRTH = [4283, 4284, 4285, 4286]; WAYS = [('all goes on', 7), ('memory emptied at every doorway', 5), ('deaf', 3), ('blind', 2), ('the name without the lamp', 2), ("another thing's name at the call", 3), ('all goes on, sees by straight lines', 6)]; WAY = [w for w, (_, c) in enumerate(WAYS) for _ in range(c)]; M, n = 4, len(WAY); N = M * n; way = np.tile(WAY, M); on = lambda w: torch.tensor(way == w)
z = torch.load(body.HERE + GROWN, map_location='cpu', weights_only=False); m = z['n']; B = body.Body(N, DICE, grown=GROWN, who=[i % m for i in range(N)], cap=1, pairs=1); B.frozen = True; print(GROWN, 'bodies', m, 'tables lived', z['visits'], 'ready', B.ready[:m].tolist(), '| lives', N, flush=True); OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); own_eye = B.codes; B.codes = lambda C, me=None: torch.where(on(6)[:, None, None], torch.from_numpy(one_eye.see(C)), own_eye(C, me)); REC = []
class T(B.room('9')):
    def sense(s):
        super().sense(); now = s.lamp > 0; food = (s.role == 0).float().argmax(1); s.named = torch.where(on(5), (food + 1 + s.ri(2, s.n)) % 3, food); w = s.word[s.i, s.named]; other = 1.4 * s.C8[w, (s.r(s.n) * s.nC[w]).long()]; s.sound = torch.where((on(5) & now & (s.sound.abs().sum(1) > 0))[:, None], other, s.sound); s.sound = s.sound * ~on(2)[:, None]; len(REC) < 128 and REC.append((s.C.copy(), s.near.copy()))
    def eff(s, a):
        o, pr = s.o.clone(), s.probe.clone(); e = super().eff(a); k = torch.where(e < 3, o[s.i, e.clamp(max=2)], -1); s.to_named = getattr(s, 'to_named', 0) + (pr & (k == s.named)).float().numpy(); s.none = getattr(s, 'none', 0) + (pr & (e == 3)).float().numpy(); return e
ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, C, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), [], time.time()
for v in range(VISITS):
    if v: f = J.fresh(M, n, opts=OP); e_ = on(1).view(M, n); st = tuple(torch.where(e_.view(M, n, *[1] * (x.dim() - 2)), y, x) if x.shape[:2] == (M, n) else x for x, y in zip(st, f)); felt = felt * ~on(1)[:, None]
    w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone()
    for _ in range(64):
        w.sense(); lk, sto, al, lamp = w.look.clone() * ~on(3)[:, None, None], w.store.float().clone(), w.alive.clone(), w.lamp.float() * ~on(4); lg, val, _, st = J.beat(p, ev(lk), ev(sto), ev(lamp), ev(w.sound.float()), ev(felt), st, OP, el=torch.full((M, n), w.took)); a = lg.reshape(N, 4).argmax(1); r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour.float(), al.float())
    store = w.store.float(); C.append({**{k: x.copy() for k, x in w.count.items()}, 'named': w.to_named, 'none': w.none}); c = C[-1]; print(f"  visit {v + 1}: all goes on {c['right'][way == 0].sum() / c['asked'][way == 0].sum():.3f} | {body.tale([c], N)[len('called, meets the right one first '):]} | {time.time() - t0:.0f} s", flush=True)
S = lambda k, w, vs, b=None: sum(C[v][k][(way == w) & (True if b is None else np.arange(N) // n == b)].sum() for v in vs); share = lambda k, w, vs, b=None: S(k, w, vs, b) / max(1, S('asked', w, vs, b)); every = range(VISITS)
for w, (name, _) in enumerate(WAYS): print(f'{name:36s} right at a call {share("right", w, every):.3f} (by birth ' + ' '.join(f'{share("right", w, every, b):.2f}' for b in range(M)) + f'; of {int(S("asked", w, every))}) | wished right {share("wished", w, every):.3f} | goes to the one NAMED {share("named", w, every):.3f} | no thing met {share("none", w, every):.2f} | first visit {share("right", w, [0]):.3f}, second and third {share("right", w, range(1, min(3, VISITS))):.3f}, later {share("right", w, range(min(3, VISITS), VISITS)):.3f}', flush=True)
torch.save(dict(C=C, way=way, birth=BIRTH, grown=GROWN, dice=DICE), body.HERE + f'whole_{os.path.basename(GROWN)[:-3]}_{DICE}.pt')
# which way of seeing keeps a thing the same from look to look?  The very patches these lives cut out, exam films; three things seen at one look, one of them seen again some looks later (which is which: only for this reading)
Cr, Ne = np.stack([x[0] for x in REC[:64]]), np.stack([x[1] for x in REC[:64]]); B2 = body.Eyes(1, torch.load(body.Ey.HERE + 'eye_2.pt', weights_only=True, map_location='cpu')).eval(); flat = Cr.reshape(-1, 24, 24, 3)
def by_net(net): return torch.cat([net(((torch.from_numpy(x).float() / 255 - .45) * 3).permute(0, 3, 1, 2)[None])[0] for x in np.array_split(flat, 40)]).numpy().reshape(*Cr.shape[:3], 8)
mc = Cr.reshape(*Cr.shape[:3], -1, 3).mean(3) / 255.; mc = mc - mc.reshape(-1, 3).mean(0); Z = {'the eye as it came (eye_2)': by_net(B2), 'the eye each body grew': np.stack([own_eye(x).numpy() for x in Cr]), 'eight straight lines': one_eye.see(Cr), 'mean colour': mc / np.maximum(np.linalg.norm(mc, axis=-1, keepdims=True), 1e-9)}
for name, q in Z.items():
    line = []
    for gap in (1, 4, 16, 40):
        ok = tot = 0
        for i in range(N):
            for t in range(8, 64 - gap, 3):
                if sorted(Ne[t, i]) != [0, 1, 2]: continue
                now = q[t, i][np.argsort(Ne[t, i])]
                for j in range(3):
                    if Ne[t + gap, i, j] >= 0: ok += (now @ q[t + gap, i, j]).argmax() == Ne[t + gap, i, j]; tot += 1
        line.append(f'{gap} looks {ok / max(1, tot):.3f} (of {tot})')
    print(f'{name:30s} the same thing again, of three:  ' + '  '.join(line), flush=True)
