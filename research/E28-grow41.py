"""Stage 1 (Claude leads, 12-22). Eight inherited strengths of the being's own record, expectation and focus.
All start at 0, where the being is exactly cross37 X. Only lifetime wholeness (dead = 0) selects. No target, no act, no role is given.
 0 eh  how far harm on the same thing rewrites its record      1 ee  how far an empty touch does
 2 eo  how far a contradicted record loosens the others        3 u   standing expectation of a thing with no record (sign free)
 4 f   one focus (1) against the old two-slot sum (0)          5 6   gains of the good / bad writes (log)   7 half life of a record (log, x96 beats)"""
import sys, time, json
from pathlib import Path
from cross37_diag import *
from joint4_data import retinal, anchor, desc
from rear2 import Core
SAME = .985; OUT = Path(r'D:\claude-tmp\claude\s\395610002517\scratchpad\grow41'); OUT.mkdir(exist_ok=True)
NAMES = ['eh', 'ee', 'eo', 'u', 'f', 'g+', 'g-', 'half']
class Being(Real):
    def bind(s, th):
        th = torch.as_tensor(th, dtype=torch.float32, device=M.DEV); th = th.expand(len(s.h), 8) if th.dim() == 1 else th
        s.eh, s.ee, s.eo = (th[:, k].clamp(0, 1) for k in range(3)); s.u = th[:, 3].clamp(-1, 1); s.f = th[:, 4].clamp(0, 1)
        s.gp, s.gn = th[:, 5].clamp(-2, 2).exp(), th[:, 6].clamp(-2, 2).exp(); s.keep = .5 ** (1 / (96 * th[:, 7].clamp(-3, 3).exp()))
        n = len(s.h); s.tk = torch.zeros(n, 3, 3, device=M.DEV); s.tv = torch.zeros(n, 3, device=M.DEV); s.tt = s.tv.clone(); s.clock = 0; s.i = torch.arange(n, device=M.DEV)
        return s
    def act(s, x):
        s.token, s.valid = anchor(x); d = [desc(x, k) for k in s.keys.unbind(1)]
        old = s.genes.write(d[0], s.val[:, 0], s.age[:, 0]) * s.gp[:, None, None] + s.genes.write(d[1], s.val[:, 1], s.age[:, 1]) * s.gn[:, None, None]
        p, a, raw, m = retinal(x); left = m; best = s.r * 0 - 99; bk = s.token * 0; bv = s.r * 0
        for _ in range(3):
            j = (raw - 9 * (~left)).argmax(1); key = p[s.i, j]; on = left.any(1)
            q = (s.tk * key[:, None]).sum(2) * (s.tv.abs() > .1); k = q.argmax(1)
            v = torch.where(q.amax(1) > SAME, s.tv[s.i, k], s.u)
            sal = v + .1 * (raw - .35 * a.abs())[s.i, j] - 50 * (~on); w = sal > best
            best = torch.where(w, sal, best); bk = torch.where(w[:, None], key, bk); bv = torch.where(w & on, v, bv)
            left = left & ((p * key[:, None]).sum(2) <= SAME)
        dk = desc(x, bk)
        one = s.genes.write(dk, bv.clamp(min=0), s.r * 0) * s.gp[:, None, None] + s.genes.write(dk, bv.clamp(max=0), s.r * 0) * s.gn[:, None, None]
        f = s.f[:, None, None]; s.p = s.genes.origin + (1 - f) * old + f * one + s.trace
        s.tv = s.tv * s.keep[:, None]
        return Core.act(s, x)
    def feel(s, a, al, dr, hit):
        """hit: the hand met something (the body's own touch sense)."""
        tok, ok = s.token, s.valid; same = (s.keys[:, 0] * tok).sum(1) > SAME
        super().observe(a, al, dr)
        t = hit & al & ok; fed = t & (s.r > 0); harm = t & (s.r < -.06); empty = t & ~fed & ~harm
        e = s.eh * harm + s.ee * empty
        s.val[:, 0] = torch.where(same, s.val[:, 0] * (1 - e), s.val[:, 0])
        q = (s.tk * tok[:, None]).sum(2) * (s.tv.abs() > .1); k = q.argmax(1); known = q.amax(1) > SAME; was = s.tv[s.i, k]
        new = torch.where(fed, 2., torch.where(known, (1 - e) * was - e, -e))
        clash = t & known & (was * (2. * fed - 1) < 0)
        s.tv = torch.where(clash[:, None], s.tv * (1 - s.eo[:, None]), s.tv)
        s.clock += 1; slot = torch.where(known, k, s.tt.argmin(1)); on = F.one_hot(slot, 3).bool() & t[:, None]
        s.tk = torch.where(on[:, :, None], tok[:, None], s.tk); s.tv = torch.where(on, new[:, None], s.tv); s.tt = torch.where(on, float(s.clock), s.tt)
def being(c0, n, th): return Being(c0.net, n, c0.genes, 'on').bind(th)
def shift(w, on, rng):
    k = torch.as_tensor(rng.integers(1, 3, w.n), device=M.DEV) * on
    w.role = (w.role + k[:, None]) % 3; w.val = torch.tensor([W.GAIN, 0., -W.HARM], device=M.DEV)[w.role]; w.food = w.role.argmin(1).cpu().numpy()
@torch.no_grad()
def live(c, w, T, at=None, rng=None, still=None):
    """at: beats when the food role moves; still: lives in which it never does. Returns mean wholeness per life and the log."""
    good = torch.zeros(w.n, device=M.DEV); log = []
    for t in range(T):
        if at is not None and t in at: shift(w, ~still, rng)
        a = c.act(M.sense9(w.picture(), c.r, w.store, c.last, w.body())); al = w.alive.clone()
        dr, hit, _ = w.step(a); c.feel(a, al, dr, hit >= 0)
        good += W.O.whole(w.store) * w.alive; role = w.role.gather(1, hit.clamp_min(0)[:, None])[:, 0]
        log.append(torch.stack([al, (hit >= 0) & al & (role == 0), w.alive], 1))
    return good / T, torch.stack(log, 1)
def grow(tag, gens=20, pop=12, per=256, T=480):
    c0 = model(tag); k = int(tag[1]); rng = np.random.default_rng(4100 + k); mu, sd = np.zeros(8), np.full(8, .45); hist = []
    for g in range(gens):
        t0 = time.time(); X = mu + sd * rng.standard_normal((pop, 8)); X[0] = 0 if g == 0 else mu
        at = np.cumsum(rng.integers(64, 129, 5)).tolist(); Y = []; L = []; m = 4                     # four strength sets at a time (memory)
        for q in range(0, pop, m):
            n = m * per; w = room(n, 57000000 + 100000 * k + 10 * g + q // m, 'color'); still = torch.arange(n, device=M.DEV) % 3 == 0
            y, l = live(being(c0, n, np.repeat(X[q:q + m], per, 0)), w, T, at, rng, still); w.pool.shutdown(); Y.append(y); L.append(l[:, -1, 2])
            del w
        y = torch.cat(Y); l = torch.cat(L)
        s = y.reshape(pop, per).mean(1).cpu().numpy(); o = np.argsort(-s)[:4]
        hist.append(dict(gen=g, mu=mu.tolist(), sd=sd.tolist(), center=float(s[0]), mean=float(s.mean()), best=float(s.max()), alive=float(l.float().mean())))
        mu = .3 * mu + .7 * X[o].mean(0); sd = np.clip(.4 * sd + .6 * X[o].std(0), .08, .6)
        print(tag, g, f"center {s[0]:.4f} mean {s.mean():.4f} best {s.max():.4f}", dict(zip(NAMES, mu.round(2).tolist())), f"{time.time()-t0:.0f}s", flush=True)
        (OUT / f'{tag}.json').write_text(json.dumps(dict(hist=hist, theta=mu.tolist())))
@torch.no_grad()
def exam(tag, seed, arms, n=512):
    c0 = model(tag)
    for name in arms:
        th = np.zeros(8) if name == 'zero' else np.array([1, 1, 1, .1, 1, 0, 0, 1.]) if name == 'hand' else np.array(json.loads((OUT / f'{tag}.json').read_text())['theta'])
        w = room(n, seed, 'color'); c = being(c0, n, th); live(c, w, 96); seq = []
        for j in range(7):
            sw.change(w, 'color', seed + 1000 + j); _, l = live(c, w, 96); seq.append(torch.stack([l[:, 0, 0], l[:, :, 1].amax(1), l[:, -1, 2]], 1))
        w.pool.shutdown(); s = torch.stack(seq, 1).cpu().numpy()
        w = room(n, seed + 5000, 'color'); y, l = live(being(c0, n, th), w, 384); w.pool.shutdown()
        np.savez_compressed(OUT / f'exam_{tag}_{seed}_{name}.npz', seq=s, fix=l[:, -1, 2].cpu().numpy(), meals=l[:, :, 1].sum(1).cpu().numpy())
        print(tag, name, f"refed {100*s[:,:,1].mean():.2f} end {100*s[:,-1,2].mean():.2f} still-room alive {100*l[:,-1,2].float().mean():.2f}", flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'grow': grow(sys.argv[2], *(int(v) for v in sys.argv[3:]))
    else: exam(sys.argv[2], int(sys.argv[3]), sys.argv[4].split(','))
