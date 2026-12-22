"""Evaluation copies only (Claude). What does the record rule of the colour organ cost?
Facts read from joint4.Native.observe: the 'good' slot changes only on a new good event, so an object that now harms
or gives nothing keeps its good record; an empty touch writes nothing.
Variants  c: a new event on the same key drops the opposite record.  e: an empty touch drops the good record of that key.
w: an empty touch also writes a small negative record.  gN: multiply the bad-record gain by N."""
import sys, time
from cross37_diag import *
from joint4_data import retinal, anchor, desc
from rear2 import Core
import flow36 as f36
SAME = .985
class Rec(Real):
    opt = ''; gain = 1.; sig = 'touch'
    def look(s, hit): s.hit = hit
    def act(s, x):
        if 'H' in s.opt:
            # Habituation in the eye: the look of a thing just touched is seen fainter (blended toward the wall colour) and comes back with time.
            # No target is chosen. The organ reads the true picture; only the core's picture fades.
            n = len(x)
            if not hasattr(s, 'hk'): s.hk = torch.zeros(n, 3, 3, device=M.DEV); s.hs = torch.zeros(n, 3, device=M.DEV)
            s.token, s.valid = anchor(x); d = [desc(x, k) for k in s.keys.unbind(1)]
            p, a, raw, m = retinal(x); sim = torch.einsum('npc,nkc->npk', p, s.hk) > SAME
            f = (sim * s.hs[:, None]).amax(2) * m
            pic = x[:, :480].reshape(n, 3, 160); wall = torch.tensor([.62, .6, .56], device=M.DEV)[None, :, None] * .75
            x2 = x.clone(); x2[:, :480] = (pic + (wall - pic) * f[:, None]).reshape(n, 480)
            s.p = s.genes.origin + sum(s.genes.write(d[k], s.val[:, k], s.age[:, k]) for k in range(2)) + s.trace
            s.hs = s.hs * s.keep
            return Core.act(s, x2)
        if 'O' in s.opt or 'N' in s.opt:                                   # diagnostic only: the true answer (or nothing) placed in the record
            col = F.normalize(s.w.col, dim=2); i = torch.arange(len(x), device=M.DEV)
            s.keys = torch.stack([col[i, s.w.role.argmin(1)], col[i, s.w.role.argmax(1)]], 1)
            good = 2. if 'O' in s.opt else 0.
            s.val = torch.stack([torch.full_like(s.r, good), torch.full_like(s.r, -1. if 'B' in s.opt else 0.)], 1); s.age = s.age * 0
        if 'P' in s.opt:
            # Standing expectation. Every look in view pulls through the organ's own good write by what is expected of it:
            # fed -> 2, touched without food -> 0, never touched -> the prior u. Nothing picks a target; the pulls simply add.
            n = len(x); i = torch.arange(n, device=M.DEV)
            if not hasattr(s, 'tk'): s.tk = torch.zeros(n, 3, 3, device=M.DEV); s.tv = torch.zeros(n, 3, device=M.DEV); s.tt = torch.zeros(n, 3, device=M.DEV)
            s.token, s.valid = anchor(x); p, a, raw, m = retinal(x)
            left = m.clone(); shift = 0; best = s.r * 0 - 9; bk = s.keys[:, 0] * 0; bv = s.r * 0
            for _ in range(3):
                j = (raw - 9 * (~left)).argmax(1); key = p[i, j]; on = left.any(1)
                q = (s.tk * key[:, None]).sum(2) * (s.tv != 0); k = q.argmax(1); known = q.amax(1) > SAME
                v = torch.where(known, s.tv[i, k].clamp(min=0) * 2., s.depth) * on
                if 'Q' in s.opt:                                             # one focus: expectation first, then how much the eye is drawn (its own salience)
                    sal = v + .1 * (raw - .35 * a.abs())[i, j] - 9 * (~on); win = sal > best
                    best = torch.where(win, sal, best); bk = torch.where(win[:, None], key, bk); bv = torch.where(win, v, bv)
                else: shift = shift + s.genes.write(desc(x, key), v, s.r * 0)
                left = left & ((p * key[:, None]).sum(2) <= SAME)
            if 'Q' in s.opt: shift = s.genes.write(desc(x, bk), bv, s.r * 0)
            s.p = s.genes.origin + shift + s.trace
            return Core.act(s, x)
        if 'S' in s.opt:
            # Own eye and own touch only. Three latest outcomes, each tied to the look of the thing (tk, tv: 1 fed, -1 not; 0 empty place).
            n = len(x); i = torch.arange(n, device=M.DEV)
            if not hasattr(s, 'tk'): s.tk = torch.zeros(n, 3, 3, device=M.DEV); s.tv = torch.zeros(n, 3, device=M.DEV); s.tt = torch.zeros(n, 3, device=M.DEV)
            p, a, raw, m = retinal(x)
            sim = torch.einsum('npc,nkc->npk', p, s.tk) * (s.tv != 0)[:, None]
            free = m & (sim.amax(2) < SAME)                                  # something in view that has no record
            j = (raw - .35 * a.abs() - 9 * (~free)).argmax(1); see = free.any(1)
            fed = s.tv > 0; g = fed.float().argmax(1)
            hold = s.keys[:, 0]
            s.keys[:, 0] = torch.where(fed.any(1)[:, None], s.tk[i, g], torch.where(see[:, None], p[i, j], hold))
            s.val[:, 0] = torch.where(fed.any(1) | see, 2., 0.); s.val[:, 1] = 0.; s.age = s.age * 0
        if 'L' in s.opt:
            # Own touches only. b: last outcome of each thing (-1 not known, 0 fed, 1 nothing, 2 harm). Roles are never read.
            n = len(x); i = torch.arange(n, device=M.DEV); col = F.normalize(s.w.col, dim=2)
            if not hasattr(s, 'b'): s.b = torch.full((n, 3), -1, device=M.DEV)
            d = (s.w.box - s.w.pos[:, None]).norm(dim=2)
            fed = s.b == 0; unk = s.b == -1
            pick = torch.where(fed.any(1), fed.float().argmax(1), torch.where(unk, d, d + 100).argmin(1))
            use = torch.ones_like(s.r) if 'K' not in s.opt else fed.any(1).float()       # K: hold a target only when one is known to feed
            s.keys[:, 0] = col[i, pick]; s.val[:, 0] = 2. * use; s.val[:, 1] = 0.; s.age = s.age * 0
        return super().act(x)
    def observe(s, a, al, change):
        old = s.val.clone(); tok = s.token; ok = s.valid
        same = (s.keys * tok[:, None]).sum(2) > SAME                       # before writing
        super().observe(a, al, change)
        if 'H' in s.opt:
            t = (s.hit >= 0) & al & ok & ((s.r <= 0) | ('A' in s.opt))       # A: every touch fades, else only touches that did not feed
            i = torch.arange(len(a), device=M.DEV); q = (s.hk * tok[:, None]).sum(2); k = torch.where(q.amax(1) > SAME, q.argmax(1), s.hs.argmin(1))
            on = F.one_hot(k, 3).bool() & t[:, None]
            s.hk = torch.where(on[:, :, None], tok[:, None], s.hk); s.hs = torch.where(on, s.depth, s.hs)
        if 'S' in s.opt or 'P' in s.opt:
            t = (s.hit >= 0) & al & ok; i = torch.arange(len(a), device=M.DEV)
            v = torch.where(s.r > 0, 1., -1.)
            q = (s.tk * tok[:, None]).sum(2) * (s.tv != 0); k = q.argmax(1); known = q.amax(1) > SAME
            wrong = t & known & (s.tv[i, k] != v)
            s.tv = torch.where(wrong[:, None], 0., s.tv)
            slot = torch.where(known, k, s.tt.argmin(1))                     # else the oldest place
            on = F.one_hot(slot, 3).bool() & t[:, None]
            s.tk = torch.where(on[:, :, None], tok[:, None], s.tk); s.tv = torch.where(on, v[:, None], s.tv)
            s.clock = getattr(s, 'clock', 0) + 1; s.tt = torch.where(on, float(s.clock), s.tt)
            s.tv = torch.where((s.tv < 0).all(1)[:, None], 0., s.tv)
        if 'L' in s.opt:
            t = (s.hit >= 0) & al; j = s.hit.clamp_min(0)[:, None]
            o = torch.where(s.r > .0, 0, torch.where(s.r < -.06, 2, 1))
            was = s.b.gather(1, j)[:, 0]
            wrong = t & (was != -1) & (was != o)                             # it was known otherwise: what was known of the others is dropped too
            s.b = torch.where(wrong[:, None], -1, s.b)
            s.b = torch.where(t[:, None], s.b.scatter(1, j, o[:, None]), s.b)
            s.b = torch.where((s.b > 0).all(1)[:, None], -1, s.b)            # nothing left: start again
        ev = (s.r.abs() > .15) & ok
        if 'c' in s.opt:
            kill = torch.stack([ev & (s.r < 0) & same[:, 0], ev & (s.r > 0) & same[:, 1]], 1)
            s.val = torch.where(kill, 0., s.val)
        if 'e' in s.opt:
            empty = (s.hit >= 0) & al & (s.r.abs() <= .15) & (s.r > -.05) & (s.r < .02) & ok
            s.val[:, 0] = torch.where(empty & same[:, 0], 0., s.val[:, 0])
            if 'w' in s.opt:
                s.keys[:, 1] = torch.where(empty[:, None], tok, s.keys[:, 1])
                s.val[:, 1] = torch.where(empty, -1., s.val[:, 1]); s.age[:, 1] = torch.where(empty, 0., s.age[:, 1])
@torch.no_grad()
def steps(w, c, n):
    out = []
    for _ in range(n):
        a = c.act(M.sense9(w.picture(), c.r, w.store, c.last, w.body())); al = w.alive.clone()
        dr, hit, _ = w.step(a)
        if hasattr(c, 'look'): c.look(hit)
        c.observe(a, al, dr)
        role = w.role.gather(1, hit.clamp_min(0)[:, None])[:, 0]
        t = (hit >= 0) & al
        out.append(torch.stack([al, t & (role == 0), t & (role == 1), t & (role == 2), w.alive], 1))
    return torch.stack(out, 1).float()
@torch.no_grad()
def main(tag, seed0, names, n=512):
    c0 = model(tag); net, genes = c0.net, c0.genes
    base = genes.slope.detach().clone()
    for name in names:
        t0 = time.time()
        up = float(name.split('u')[1]) if 'u' in name else 1.; opt, g = (name.split('u')[0].split('g') + ['1'])[:2]
        genes.slope.data.copy_(base); genes.slope.data[1] *= float(g); genes.slope.data[0] *= up
        dep, half = (float(v) for v in name.split('d')[1].split('t')) if 'd' in name else (0., 1.)
        opt = opt.split('d')[0]
        def make():
            c = Rec(net, n, genes, 'on'); c.opt = opt.replace('base', ''); c.w = w; c.depth = dep; c.keep = .5 ** (1 / half); return c
        w = room(n, seed0, 'color'); c = make(); steps(w, c, 96); seq = []
        for j in range(7):
            sw.change(w, 'color', seed0 + 1000 + j); y = steps(w, c, 96)
            seq.append(torch.stack([y[:, 0, 0], y[:, :, 1].amax(1), y[:, -1, 4], y[:, :, 2].sum(1), y[:, :, 3].sum(1)], 1))
        w.pool.shutdown(); s = torch.stack(seq, 1).cpu().numpy()
        w = room(n, seed0 + 5000, 'color'); c = make(); y = steps(w, c, 384); w.pool.shutdown()
        fix = [float(y[:, -1, 4].mean()), float(y[:, :, 1].sum(1).mean())]
        np.savez_compressed(OUT / f'{tag}_{seed0}_{name}.npz', seq=s, fixalive=y[:, -1, 4].cpu().numpy())
        al = s[:, :, 0].sum()
        print(f"{tag} {name:8s} refed/all {100*s[:,:,1].mean():.2f}  refed/alive {100*s[:,:,1].sum()/al:.2f}  end {100*s[:,-1,2].mean():.2f}  "
              f"empty,harm per living stage {s[:,:,3].sum()/al:.2f} {s[:,:,4].sum()/al:.2f} | fixed room alive {100*fix[0]:.2f} meals {fix[1]:.2f}  ({time.time()-t0:.0f}s)", flush=True)
from pathlib import Path
OUT = Path(r'D:\claude-tmp\claude\s\395610002517\scratchpad\op56'); OUT.mkdir(exist_ok=True)
if __name__ == '__main__': main(sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), int(sys.argv[4]) if len(sys.argv) > 4 else 512)
