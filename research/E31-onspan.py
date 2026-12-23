"""Rearing without cutting life at every door (gate 11, small). An infant walks from room to room; its memory and last feeling go along. It is born again empty only when it has died, or by lot at one door in eight.
Nothing else is new: same rooms, same net, same worth, same learning; a learning stretch is still 64 beats, but begins from the memory the infant really had.
Two arms reared in one pass, same births: 'on' walks on, 'cut' is emptied at every door as before.      python onward.py UPDATES BRAIN...      env as flock.py"""
import sys, torch, time, json, inspect; import flock as F, infant2 as I
from torch.nn import functional as f_
DEV, K, D, A, L = F.DEV, F.K, F.D, F.A, F.L; KS = 'ADGHKNPR'; EYE = torch.eye(A, device=DEV); EVERY = int(F.os.environ.get('EVERY', 60)); H = F.HID['corr']
src = inspect.getsource(F.learn); old = 'torch.zeros(m_, len(q), HID[net], device=DEV)'; assert src.count(old) == 1
SPAN = int(F.os.environ.get('SPAN', 3)); ns = dict(vars(F)); exec(src.replace(old, 'H0[:, q]').replace('def learn(net,', 'def learn(H0, net,'), ns); learn = ns['learn']; ns['L'] = L * SPAN      # what is learnt from one look back now reaches over SPAN rooms, so that a use in the third can teach the keeping in the first
def twin(x):
    if torch.is_tensor(x): return x.clone()
    if isinstance(x, dict): return {k: twin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return type(x)(twin(v) for v in x)
    if hasattr(x, '__dict__') and not isinstance(x, (torch.Generator, type)) and not callable(x): y = object.__new__(type(x)); y.__dict__ = {k: twin(v) for k, v in vars(x).items()}; return y
    return x
@torch.no_grad()
def stretch(p, h, felt, g, hid=False, act=True, hunger=True, again=None, dead=None):      # again: a room lived before (its things, its rules, its kind), as it stood at the first door
    M, n = h.shape[:2]; per = n // 8; N = M * n; i = torch.arange(N, device=DEV); V = lambda x: x.view(M, 1, n, *x.shape[1:]); Z = [[] for _ in range(11)]
    if again is not None: ws, kind = twin(again[0]), again[1]; order = kind.argsort(stable=True); back = order.argsort()
    else: ws = [I.WORLDS[k](per * M, g, hid) for k in KS]; kind = (torch.stack([torch.rand(n, generator=g, device=DEV).argsort() for _ in range(M)]) // per).flatten(); order = kind.argsort(stable=True); back = order.argsort()
    if hunger and again is None:
        for k, w in zip(KS, ws):
            if k in F.HUNGRY: w.drain = w.drain * F.HUNGER
    stretch.room = (twin(ws), kind)
    if dead is not None:      # who died in an earlier room of this span stays dead till its end
        for w, x in zip(ws, dead[order].split(per * M)): w.alive = w.alive & ~x
    for _ in range(L):
        for w in ws: w.sense()
        c = lambda k: torch.cat([getattr(w, k) for w in ws])[back]; ob = (c('look'), torch.stack([c('store'), c('lamp')], 1), felt, c('sound')); al = c('alive').float()
        h, lg, v, _ = F.fwd('corr', p, *map(V, ob), h); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0] if act else lp.argmax(1)
        rw, e, ok, pr, _ = [torch.cat(x)[back] for x in zip(*[w.step(x) for w, x in zip(ws, a[order].split(per * M))])]
        for z, x in zip(Z, (*ob, a, lp[i, a], v.reshape(N), rw, al, ok.float(), pr.float())): z.append(x)
        felt = torch.cat([f_.pad(ob[0], (0, 0, 0, 1))[i, e], EYE[e], EYE[a], rw[:, None] * 10], 1) * al[:, None]
    return [torch.stack([y.view(M, n, *y.shape[1:]) for y in z], 1) for z in Z], h, felt, torch.cat([w.alive for w in ws])[back], kind
def right(Z, kind):
    M, _, n = Z[4].shape; ok, pr = Z[9] * Z[10], Z[10]; kd = kind.view(M, 1, n); return torch.stack([(ok * (kd == j)).sum((1, 2)) / (pr * (kd == j)).sum((1, 2)).clamp(min=1) for j in range(8)], 1)
def look(p, doors=8, n=1024):      # held-back things, nobody starves, surest act. walking on for eight rooms (mean over rooms 5-8), and emptied at every door
    M = len(next(iter(p.values()))); I.Base.floor = .2; res = []
    for carry in (True, False):
        g = torch.Generator(device=DEV).manual_seed(9); h = torch.zeros(M, n, H, device=DEV); felt = torch.zeros(M * n, D + 2 * A + 1, device=DEV); s = []
        for d in range(doors if carry else 4):
            if not carry: h, felt = h * 0, felt * 0
            Z, h, felt, _, kind = stretch(p, h, felt, g, True, False, False); s.append(right(Z, kind))
        res.append(torch.stack(s[-4:]).mean(0).cpu())
    I.Base.floor = 0.; return res
def comeback(p, gap, n=2048):      # right acts in the first 12 beats of a room lived in GAP rooms ago, less the same in a room never seen; held-back things
    M = len(next(iter(p.values()))); g = torch.Generator(device=DEV).manual_seed(60 + gap); I.Base.floor = .2; h = torch.zeros(M, n, H, device=DEV); felt = torch.zeros(M * n, D + 2 * A + 1, device=DEV); f = lambda Z: Z[9][:, :12].mean((1, 2)); d = []
    for rep in range(3):
        _, h, felt, _, _ = stretch(p, h, felt, g, True, False, False); R = stretch.room
        for _ in range(gap): _, h, felt, _, _ = stretch(p, h, felt, g, True, False, False)
        a = f(stretch(p, h, felt, g, True, False, False, again=R)[0]); b = f(stretch(p, h, felt, g, True, False, False)[0]); d.append(torch.stack([a, b]))
    I.Base.floor = 0.; return torch.stack(d).mean(0).cpu()
if __name__ == '__main__':      # python onhome.py UPDATES home|roam BRAIN...
    U, arm, tags = int(sys.argv[1]), sys.argv[2], sys.argv[3:]; sd = [torch.load(f'out/keep/{t}.pt', weights_only=True, map_location=DEV) for t in tags]; sd = [{k: v.to(DEV) for k, v in F.grown({k: v.cpu() for k, v in q.items()}, int(x[-3:])).items()} if F.CELLS and 'post2.weight' not in q else q for q, x in zip(sd, tags)]; names = [f'{arm} {t[-3:]}' for t in tags]
    p = {k: torch.stack([s[k] for s in sd]).float() for k in sd[0] if k != 'eye'}; opt = F.Adam(p); M, n = len(sd), F.B; g = torch.Generator(device=DEV).manual_seed(4200); BACK = float(F.os.environ.get('BACK', .5)); lot = __import__('random').Random(7); h = torch.zeros(M, n, H, device=DEV); felt = torch.zeros(M * n, D + 2 * A + 1, device=DEV); log = []
    for u in range(U + 1):
        if u % EVERY == 0:
            on, em = look(p); c1, c4 = comeback(p, 1), comeback(p, 4); log.append(dict(u=u, on=on.tolist(), emptied=em.tolist(), back1=c1.tolist(), back4=c4.tolist()))
            for m, t in enumerate(names): print(f'{time.strftime("%H:%M")} EXAM {t} {u} {u * n * SPAN / 1e6:.2f}M | back after 1 room {c1[0, m]:.3f} new {c1[1, m]:.3f} gain {c1[0, m] - c1[1, m]:+.3f} | after 4 {c4[0, m]:.3f} new {c4[1, m]:.3f} gain {c4[0, m] - c4[1, m]:+.3f} | walking on {on[m].mean():.3f} emptied {em[m].mean():.3f} | ' + ' '.join(f'{k} {x:.2f}' for k, x in zip(KS, on[m])), flush=True)
            json.dump(log, open(f'out/onspan{arm}.json', 'w')); [torch.save({k: v[m].cpu() for k, v in p.items()}, f'out/onspan{arm}_{names[m][-3:]}.pt') for m in range(M)]
        if u == U: break
        h0 = h; Zs = []; seen = []; dead = torch.zeros(M * n, dtype=torch.bool, device=DEV)
        for d in range(SPAN):      # home: half the later rooms are one lived in earlier in this span, never the one just left; nothing tells it so
            again = seen[lot.randrange(d - 1)] if arm == 'home' and d > 1 and lot.random() < BACK else None
            Z, h, felt, al, _ = stretch(p, h, felt, g, again=again, dead=dead); Zs.append(Z); seen.append(stretch.room); dead = dead | ~al
        learn(h0, 'corr', p, opt, [torch.cat(z, 1) for z in zip(*Zs)], g); del Zs, seen; gone = dead.view(M, n) | (torch.rand(M, n, generator=g, device=DEV) < .125); h = h * ~gone[:, :, None]; felt = felt * ~gone.flatten()[:, None]
        if u % 20 == 0: print(f'{time.strftime("%H:%M")} u {u} lived to the end {[round(x, 2) for x in (~dead).view(M, n).float().mean(1).tolist()]} peak GB {torch.cuda.max_memory_allocated() / 1e9:.1f}', flush=True)
