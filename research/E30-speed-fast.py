"""Fast living loop: same being (grow41.Being), same worlds (World 'color' / world32.Rooms, no peer, body without skin), several lineages at once.
  live(c, w, T, at, rng, still)            as grow41.live
  live_many(cs, ws, T, ats, rngs, stills)  the same for K beings in K worlds of equal size, stepped as one batch; each world keeps its own random stream
  lived(net, genes, th, w), lived_many     as rear43.lived
  exam(tag, seed, arms, n), exam_many      as grow41.exam (returns the figures, writes only where told)
How: physics in numba threads (phys.py, the same mj_step); every card operation of a beat sits in ONE function without waits (Engine._beat), which on the
card is captured once as a CUDA graph and replayed; one upload and one download a beat. The being and the world objects are copied in at the start
and written back at the end, so old code can go on with them. Not supported (refused): peers, skin, TestRoom laws, beings with another act() or feel()."""
import os, sys, time
import numpy as np
import grow41 as G
from grow41 import M, W, F, torch, room, sw
from world32 import Rooms
from assay import World as Room                                                           # restore.World: its own random stream for every life
from phys import Physics
DEV, O = M.DEV, W.O; CUDA = str(DEV).startswith('cuda'); THREADS = int(os.environ.get('SPEED_THREADS', '16')); GRAPH = os.environ.get('SPEED_GRAPH', '1') == '1'
SAME = G.SAME; STATE = ('h', 'r', 'last', 'keys', 'val', 'age', 'freq', 'trace', 'tk', 'tv', 'tt'); BIND = ('eh', 'ee', 'eo', 'u', 'f', 'gp', 'gn', 'keep')
WORLD = ('store', 'alive', 'meals', 'harms', 'col'); _RB = W.RB
class Engine:
    def __init__(s, K, n):
        s.K, s.n, s.N = K, n, K * n; N = s.N; z = lambda *a, t=torch.float32: torch.zeros(*a, dtype=t, device=DEV)
        s.I = z(N, 25); s.U = torch.zeros(N, 25, pin_memory=CUDA); s.un = s.U.numpy(); s.out = z(3, N, t=torch.int32); s.D = torch.zeros(3, N, dtype=torch.int32, pin_memory=CUDA)
        s.h, s.r, s.last, s.keys, s.val, s.age, s.freq, s.trace = z(N, 128), z(N), z(N, 9), z(N, 2, 3), z(N, 2), z(N, 2), z(N, 9), z(N, 64, 9)
        s.tk, s.tv, s.tt, s.clock = z(N, 3, 3), z(N, 3), z(N, 3), z(1); s.p, s.token, s.valid = z(N, 64, 9), z(N, 3), z(N, t=torch.bool)
        for k in BIND: setattr(s, k, z(N))
        s.store, s.alive, s.meals, s.harms, s.col, s.good = z(N), z(N, t=torch.bool), z(N), z(N), z(N, 3, 3), z(N); s.x, s.a, s.al = z(N, 497), z(N, t=torch.long), z(N, t=torch.bool)
        s.wx, s.bx = z(K, 512, 497), z(K, 1, 512); s.wh, s.bh = z(K, 384, 128), z(K, 1, 384); s.wn, s.bn = z(K, 192, 128), z(K, 1, 192)     # x -> cell gates + present-sense part of the foretelling; old state -> gates; new state -> foretelling + far
        s.prea, s.pw, s.pb = z(N, 128, 9), z(N, 128, 1), z(N, 1); s.fw, s.fb = z(N, 64, 1), z(N, 1); s.origin, s.slope = z(N, 64, 9), z(K, 34, 576); s.rates = z(N, 4)
        s.i = torch.arange(N, device=DEV); s.eye9 = torch.eye(9, device=DEV); s.eye3 = torch.eye(3, device=DEV, dtype=torch.bool)
        s.cols = O.COLS.to(DEV); s.cz = torch.cos(s.cols)[None]; s.row = torch.arange(O.H_, device=DEV).float()[None, :, None] + .5 - O.HOR
        s.c3 = lambda v: v.to(DEV).float()[None, :, None, None]; s.sky, s.ground, s.wall = s.c3(W.G.SKY), s.c3(W.G.GROUND), W.G.COLOR.to(DEV)[1].float()[None, :, None]
        img = W.BG.to(DEV).expand(1, O.H_, O.W_, 3).clone(); img[:, :6] = 0.; s.dark = F.avg_pool2d(img.permute(0, 3, 1, 2).contiguous(), 4).flatten(1)
        ix = torch.arange(160, device=DEV); s.off = (ix % 16 - 7.5) * .085; s.low = ix[None] >= 48; s.bins = torch.arange(-8, 9, device=DEV) * .1; s.graph = None
    # ---------------------------------------------------------------- in / out
    @torch.no_grad()
    def load(s, cs, ws):
        K, n = s.K, s.n; w0 = ws[0]; assert len(cs) == len(ws) == K and not (W.SKIN or W.MISS or W.AGENCY)
        for c, w in zip(cs, ws):
            assert type(c).act is G.Being.act and type(c).feel is G.Being.feel and c.on == 'on' and not c.block, 'being with another act/feel'
            assert type(w) in (W.World, Room, Rooms) and type(w) is type(w0) and w.mode == 'none' and not w.press_cost and w.n == n and (w.t, w.dark, w.box_h, w.drain) == (w0.t, w0.dark, w0.box_h, w0.drain), 'world not supported'
        cat = lambda o, k: torch.cat([getattr(v, k) for v in o])
        for k in STATE + BIND: getattr(s, k).copy_(cat(cs, k))
        for k in WORLD: getattr(s, k).copy_(cat(ws, k))
        assert len({c.clock for c in cs}) == 1; s.clock.fill_(cs[0].clock); s.good.zero_()
        st = lambda f: torch.stack([f(c) for c in cs]); per = lambda f: st(f).repeat_interleave(n, 0)
        for c in cs: assert len(c.net._modules['cell']._forward_pre_hooks) == 0
        s.wx.copy_(st(lambda c: torch.cat([c.net.cell.weight_ih, c.net.prex.weight * float(c.net.skp > 0)]))); s.wh.copy_(st(lambda c: c.net.cell.weight_hh))
        s.bx.copy_(st(lambda c: torch.cat([c.net.cell.bias_ih, c.net.pre[0].bias]))[:, None]); s.bh.copy_(st(lambda c: c.net.cell.bias_hh)[:, None])
        s.wn.copy_(st(lambda c: torch.cat([c.net.pre[0].weight[:, :128], c.net.far[0].weight[:, :128]]))); s.bn[:, 0, :128] = 0; s.bn[:, 0, 128:].copy_(st(lambda c: c.net.far[0].bias))
        s.prea.copy_(per(lambda c: c.net.pre[0].weight[:, 128:])); s.pw.copy_(per(lambda c: c.net.pre[2].weight[480, :, None])); s.pb.copy_(per(lambda c: c.net.pre[2].bias[480:481]))
        s.fw.copy_(per(lambda c: c.net.far[2].weight[0, :, None])); s.fb.copy_(per(lambda c: c.net.far[2].bias)); s.origin.copy_(per(lambda c: c.genes.origin))
        s.slope.copy_(st(lambda c: c.genes.slope.flatten(0, 1).flatten(1))); s.rates.copy_(per(lambda c: c.genes.rates))
        s.boxh, s.drain, s.darkt, s.t, s.ws, s.cs, s.rooms = w0.box_h, w0.drain, w0.dark, w0.t, ws, cs, isinstance(w0, Rooms); key = (s.boxh, s.drain)
        if s.graph is not None and s.gkey != key: s.graph = None
        s.gkey = key
        num = lambda k: np.concatenate([getattr(w, k) for w in ws]).copy(order='C'); s.q, s.touch, s.ctrl, s.boxn = num('q'), num('touch'), num('ctrl'), num('boxn')
        for j, w in enumerate(ws):                                                           # the world's own placing code works on these arrays
            for k in ('q', 'touch', 'ctrl', 'boxn'): setattr(w, k, getattr(s, k)[j * n:(j + 1) * n])
        s.role = np.concatenate([w.role.cpu().numpy() for w in ws]); s.wval = np.concatenate([w.val.cpu().numpy() for w in ws])
        if s.rooms:
            s.law, s.cuts, s.phase, s.side, s.two = (num(k) for k in ('law', 'cuts', 'phase', 'side', 'two')); s.maps = np.concatenate([w.maps for w in ws], 1); s.effects = w0.effects.cpu().numpy(); s.p1, s.p2, s.nn = s.law == 1, s.law == 2, np.arange(s.N)
        s.phys = Physics(w0.m, [d for w in ws for d in w.d], THREADS); s.fresh = True
        return s
    @torch.no_grad()
    def save(s):
        n = s.n; food = s.role.argmin(1); ck = int(s.clock.item())
        for j, (c, w) in enumerate(zip(s.cs, s.ws)):
            e = slice(j * n, (j + 1) * n)
            for k in STATE + ('p', 'token', 'valid'): setattr(c, k, getattr(s, k)[e].clone())
            c.clock = ck
            for k in WORLD[:4]: setattr(w, k, getattr(s, k)[e].clone())
            for k in ('q', 'touch', 'ctrl', 'boxn'): setattr(w, k, getattr(s, k)[e].copy())
            w.role = torch.as_tensor(s.role[e].copy(), device=DEV); w.val = torch.as_tensor(s.wval[e].copy(), device=DEV); w.food = food[e].copy(); w.t = s.t; w._sync()
        s.ws = s.cs = s.phys = None
    # ---------------------------------------------------------------- one beat on the card: see, choose, reach, feel (everything that needs no physics)
    def _lin(s, x, w, b):
        if s.K == 1: return F.linear(x, w[0], b[0, 0])
        return torch.baddbmm(b, x.view(s.K, s.n, -1), w.transpose(1, 2)).flatten(0, 1)
    def _rays(s, box, o, ang):                                                               # World._rays without the peer
        d = torch.stack([torch.cos(ang), torch.sin(ang)], -1); d = torch.where(d.abs() < 1e-6, 1e-6, d)
        dw = ((torch.where(d > 0, W.S, 0.) - o[:, None]) / d).amin(-1)
        t1 = (box[:, :, None] - W.BOX - o[:, None, None]) / d[:, None]; t2 = (box[:, :, None] + W.BOX - o[:, None, None]) / d[:, None]
        tn, tf = torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1); ok = (tf >= tn) & (tf > 0)
        return dw, torch.where(ok, tn.clamp(min=0), float('inf')), torch.where(ok, tf, float('inf'))
    def _see(s, box, eye, gaze, pitch):                                                      # World.picture then the 4 x 4 pooling of sense9
        FY, E = O.FY, O.EYE; dw, db, df = s._rays(box, eye, gaze[:, None] - s.cols[None]); r = s.row + (FY * torch.tan(pitch))[:, None, None]
        def paint(img, z, hgt, col, on=None):
            m = (r >= (-FY * (hgt - E) / z)[:, None]) & (r <= (FY * E / z)[:, None]); m = m if on is None else m & on[:, None]
            return torch.where(m[:, None], (col * (1 - z / 14).clamp(.3, 1)[:, None])[:, :, None], img)
        img = torch.where((r < 0)[:, None], s.sky, s.ground); img = paint(img, (dw * s.cz).clamp(min=.05), _RB.WALL_H, s.wall)
        dist, ki = db.min(1); on = torch.isfinite(dist); bc = s.col[s.i[:, None], ki].transpose(1, 2); zn = (dist * s.cz).clamp(min=.05)
        img = paint(img, zn, s.boxh, bc, on); far = torch.gather(df, 1, ki[:, None])[:, 0] * s.cz
        lid = on[:, None] & (r >= (-FY * (s.boxh - E) / far.clamp(min=.05))[:, None]) & (r < (-FY * (s.boxh - E) / zn)[:, None])
        img = torch.where(lid[:, None], (bc * 1.15 * (1 - zn / 14).clamp(.3, 1)[:, None]).clamp(max=1)[:, :, None], img)
        return F.avg_pool2d(img.contiguous(), 4).flatten(1)
    def _basis(s, angle, size):                                                              # Synapses.write up to the weights: [N, q, 17]
        g = s.rates; return torch.softmax(-((angle[..., None] - s.bins) * g[:, None, 2:3].exp()).square(), -1), (size * g[:, 1:2].exp()).tanh()
    def _beat(s):
        I = s.I; q, touch, box, role, wval, lit = I[:, :8], I[:, 8:12], I[:, 12:18].view(-1, 3, 2), I[:, 18:21], I[:, 21:24], I[:, 24] > 0; ar = s.i
        pos, yaw, nyaw, pitch = q[:, :2], q[:, 2], q[:, 3], q[:, 4]; gaze = yaw + nyaw
        eye = pos + W.EYE_FWD * torch.cos(pitch)[:, None] * torch.stack([torch.cos(gaze), torch.sin(gaze)], 1)
        pic = torch.where(lit[:, None], s._see(box, eye, gaze, pitch), s.dark)
        x = torch.cat([pic, s.r[:, None], s.store[:, None], s.last, (nyaw / W.YAW_MAX)[:, None], (pitch / W.PITCH_MAX)[:, None], torch.tanh(touch / 100.)], 1)
        # ---- Being.act: eye, record, focus
        p = x[:, :480].reshape(-1, 3, 160).transpose(1, 2); ang = x[:, 491, None] * 1.571 - s.off; raw = p.amax(2); m = (raw > .68) & s.low; p = F.normalize(p, dim=2); aa = ang.abs()
        k = (raw - .35 * aa - 2. * (~m)).argmax(1); token = p[ar, k]; valid = m[ar, k] & (aa[ar, k] < .42)
        sim = (p[:, None] * s.keys[:, :, None]).sum(3); hit = (sim > .996) & m[:, None]; cnt = hit.sum(2)
        d_ang, d_n = (ang[:, None] * hit).sum(2) / cnt.clamp_min(1), cnt.float()
        left = m; best = s.r * 0 - 99; bk = token * 0; bv = s.r * 0; view = raw - .35 * aa; known = s.tv.abs() > .1
        for _ in range(3):
            j = (raw - 9. * (~left)).argmax(1); key = p[ar, j]; on = left.any(1); qq = (s.tk * key[:, None]).sum(2) * known; qm, k = qq.max(1)
            v = torch.where(qm > SAME, s.tv[ar, k], s.u); sal = v + .1 * view[ar, j] - 50. * (~on); w = sal > best
            best = torch.where(w, sal, best); bk = torch.where(w[:, None], key, bk); bv = torch.where(w & on, v, bv); left = left & ((p * key[:, None]).sum(2) <= SAME)
        hit = ((p * bk[:, None]).sum(2) > .996) & m; cnt = hit.sum(1); k_ang, k_n = (ang * hit).sum(1) / cnt.clamp_min(1), cnt.float()
        B, size = s._basis(torch.cat([d_ang, k_ang[:, None]], 1), torch.cat([d_n, k_n[:, None]], 1)); gain = s.rates[:, :1].exp()
        old = (s.val.abs() * gain).tanh() * torch.exp(-s.age * F.softplus(s.rates[:, 3:4]) * .001) * size[:, :2] * torch.stack([s.gp, s.gn], 1) * (1 - s.f)[:, None]
        pos1, neg1 = bv.clamp(min=0), bv.clamp(max=0); f = s.f * size[:, 2]
        cp = (B[:, :2] * (old * (s.val > 0))[:, :, None]).sum(1) + B[:, 2] * (f * s.gp * (pos1 * gain[:, 0]).tanh())[:, None]
        cn = (B[:, :2] * (old * (s.val < 0))[:, :, None]).sum(1) + B[:, 2] * (f * s.gn * (neg1.abs() * gain[:, 0]).tanh())[:, None]
        c = torch.cat([cp, cn], 1); dw = (c @ s.slope[0] if s.K == 1 else torch.bmm(c.view(s.K, s.n, 34), s.slope).flatten(0, 1)).view(-1, 64, 9)
        P = s.origin + dw + s.trace; tv = s.tv * s.keep[:, None]
        # ---- Core.act: cell, foretelling of its own feeling only, far head
        gx = s._lin(x, s.wx, s.bx); gh = s._lin(s.h, s.wh, s.bh); (ir, ii, inn), (hr, hi, hn) = gx[:, :384].chunk(3, 1), gh.chunk(3, 1)
        new = (inn + hn * (hr + ir).sigmoid()).tanh(); h = (s.h - new) * (hi + ii).sigmoid() + new; z = s._lin(h, s.wn, s.bn)
        near = (((z[:, :128] + gx[:, 384:])[:, :, None] + s.prea).tanh() * s.pw).sum(1) + s.pb
        unit = (z[:, 128:, None] + P).tanh(); lg = near + ((unit * s.fw).sum(1) + s.fb); a = lg.argmax(1); J = (1 - unit.square()) * s.fw
        # ---- World.step without the physics: hand, store, death
        al = s.alive.clone(); w0 = O.whole(s.store); ae = torch.where(al & lit, a, 0); _, db, _ = s._rays(box, pos, yaw[:, None]); dist, k = db[:, :, 0].min(1)
        hit = (ae == 4) & (dist <= W.REACH) & (dist < float('inf')); kind = torch.where(hit, k, -1); dv = torch.where(hit, wval[ar, k], 0.); rk = role[ar, k]
        store = (s.store + dv - s.drain * al).clamp(0, 1) * al; died = al & (store <= 0); alive = al & ~died; dr = (O.whole(store) - w0) * al
        # ---- Being.feel
        r = 10 * dr; last = s.eye9[a] * al[:, None]; same = (s.keys[:, 0] * token).sum(1) > SAME; jn = J / J.square().sum(1, keepdim=True).clamp_min(.05)
        s.freq.lerp_(last, .138303); s.trace.lerp_(-2.866478 * jn * s.freq[:, None].pow(5.158334), .302258)
        mask = ((r.abs() > .15) & valid)[:, None] & torch.stack([r > 0, r < 0], 1)
        keys = torch.where(mask[:, :, None], token[:, None], s.keys); val = torch.where(mask, r[:, None], s.val); s.age.copy_(torch.where(mask, 0., s.age + 1))
        t = hit & al & valid; fed = t & (r > 0); harm = t & (r < -.06); e = s.eh * harm + s.ee * (t & ~fed & ~harm)
        s.val.copy_(torch.stack([torch.where(same, val[:, 0] * (1 - e), val[:, 0]), val[:, 1]], 1)); s.keys.copy_(keys)
        qq = (s.tk * token[:, None]).sum(2) * (tv.abs() > .1); qm, k = qq.max(1); kn = qm > SAME; was = tv[ar, k]
        new = torch.where(fed, 2., torch.where(kn, (1 - e) * was - e, -e)); clash = t & kn & (was * (2. * fed - 1) < 0); tv = torch.where(clash[:, None], tv * (1 - s.eo[:, None]), tv)
        s.clock.add_(1); on = s.eye3[torch.where(kn, k, s.tt.argmin(1))] & t[:, None]
        s.tk.copy_(torch.where(on[:, :, None], token[:, None], s.tk)); s.tv.copy_(torch.where(on, new[:, None], tv)); s.tt.copy_(torch.where(on, s.clock, s.tt))
        # ---- keep
        s.x.copy_(x); s.a.copy_(a); s.al.copy_(al); s.h.copy_(h); s.r.copy_(r); s.last.copy_(last); s.p.copy_(P); s.token.copy_(token); s.valid.copy_(valid)
        s.store.copy_(store); s.alive.copy_(alive); s.meals.add_(hit & (rk == 0)); s.harms.add_(hit & (rk == 2)); s.good.add_(O.whole(store) * alive)
        s.out.copy_(torch.stack([ae, kind, al]).int())
        if s.trace_lg is not None: s.trace_lg.copy_(lg)
    trace_lg = None
    def think(s):
        """Upload the body, run the beat, bring back (act that moves the body, box touched, was alive)."""
        u = s.un; u[:, :8] = s.q; u[:, 8:12] = s.touch
        if s.fresh: u[:, 12:18] = s.boxn.reshape(-1, 6); s.fresh = False
        u[:, 18:21] = s.role; u[:, 21:24] = s.wval; u[:, 24] = s.t >= s.darkt
        if CUDA and GRAPH and s.graph is None: s.capture()
        s.I.copy_(s.U, non_blocking=True)
        s.graph.replay() if s.graph is not None else s._beat()
        if not CUDA: s.D.copy_(s.out)
        else: s.D.copy_(s.out, non_blocking=True); s.ev = getattr(s, 'ev', None) or torch.cuda.Event(); s.ev.record(); 
    def wait(s):
        if CUDA: s.ev.synchronize()
        return s.D.numpy()
    def capture(s):
        """Record the beat once. The recording itself runs nothing, but the warm-up beat does, so the state is put back afterwards."""
        keep = {k: getattr(s, k).clone() for k in STATE + WORLD + ('clock', 'good', 'p', 'token', 'valid')}; s._beat(); g = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(g): s._beat()
        for k, v in keep.items(): getattr(s, k).copy_(v)
        s.graph = g
    def move(s, d):
        """World.step on the processor: placing touched boxes, driving the body, the physics."""
        an, kind, al = d; n = s.n
        for i in np.nonzero(kind >= 0)[0]:
            w = s.ws[i // n]; e = int(i % n); w._place_box(e, int(kind[i])); s.un[i, 12:18] = s.boxn[i].reshape(-1)
            if s.role[i, kind[i]] == 0: w.last_meal[e] = s.t; w.pst[e] = 0
        c = s.ctrl; c[:] = 0.; c[:, 0] = W.F_FWD * (an == 1); c[:, 1] = W.T_YAW * ((an == 2) * 1. - (an == 3)); c[:, 2] = W.T_NECK * ((an == 5) * 1. - (an == 6)); c[:, 3] = W.T_NECK * ((an == 7) * 1. - (an == 8))
        s.phys.run(np.nonzero(al)[0], c, s.q, s.touch, W.BEAT, W.FRAME); s.t += 1
        if s.rooms: s.refresh()
    def refresh(s):                                                                          # Rooms.refresh over all worlds
        j = (s.cuts <= s.t).sum(1); r = s.maps[j, s.nn].copy(); u = s.boxn[:, :, 0] * (s.side * (-1) ** j)[:, None]; u[s.two, 2] = np.inf
        k = u.argsort(1).argsort(1); k[s.two] = np.array([0, 2, 1])[k[s.two]]; r[s.p1] = k[s.p1]; t = s.p2; r[t] = (((s.phase[t] + s.t) // 12 + j[t]) % 3)[:, None]
        s.role = r; s.wval = s.effects[r]
_ENG = {}
def engine(K, n, slot=0):
    k = (K, n, slot)
    if k not in _ENG:
        for o in [o for o in _ENG if o[1:] == (n, slot) or o[1] != n]: del _ENG[o]
        _ENG[k] = Engine(K, n)
    return _ENG[k]
def release():
    """Give back the engines' card memory."""
    _ENG.clear()
    if CUDA: torch.cuda.empty_cache()
def drive(E, T, pre, mid, post):
    """T beats of one engine, or of two in turn (one is in its physics on the processor while the other is on the card).
    pre(e, t): before the beat; mid(e, t): copies on the card after it is sent; post(e, t, d): on the processor after the physics."""
    def send(e, t):
        if t < T: pre(e, t); e.think(); mid(e, t)
    def move(e, t, d): e.move(d); post(e, t, d)
    if len(E) == 1:
        e, = E
        for t in range(T): send(e, t); move(e, t, e.wait())
        return
    a, b = E; send(a, 0); da = a.wait().copy(); send(b, 0)
    for t in range(T):
        move(a, t, da); db = b.wait().copy(); send(a, t + 1); move(b, t, db)
        if t + 1 < T: da = a.wait().copy(); send(b, t + 1)
def halves(K, split):
    split = SPLIT if split is None else split; h = (K + 1) // 2; return [slice(0, h), slice(h, K)] if split and K > 1 else [slice(0, K)]
SPLIT = os.environ.get('SPEED_SPLIT', '0') == '1'
def cut(v, n): return [v[:, j * n:(j + 1) * n] for j in range(v.shape[1] // n)]
@torch.no_grad()
def live_many(cs, ws, T, ats=None, rngs=None, stills=None, split=None):
    """-> list of (mean wholeness per life, log [n, T, 3]) as grow41.live gives them, one per being."""
    K, n = len(ws), ws[0].n; H = halves(K, split); E = []; val = np.array([W.GAIN, 0., -W.HARM], np.float32)
    for q, h in enumerate(H):
        e = engine(h.stop - h.start, n, q).load(cs[h], ws[h]); e.part = h; e.L = np.zeros((T, 2, e.N), bool); e.live_ = torch.empty(T, e.N, dtype=torch.bool, device=DEV); e.ar = np.arange(e.N); E.append(e)
    def pre(e, t):
        if ats is None: return
        for j, at in enumerate(ats[e.part]):
            if at is not None and t in at:                                                   # grow41.shift
                q = slice(j * n, (j + 1) * n); k = rngs[e.part][j].integers(1, 3, n) * (~stills[e.part][j]).cpu().numpy(); e.role[q] = (e.role[q] + k[:, None]) % 3; e.wval[q] = val[e.role[q]]
    def mid(e, t): e.live_[t] = e.alive
    def post(e, t, d): al = d[2] > 0; e.L[t, 0] = al; e.L[t, 1] = (d[1] >= 0) & al & (e.role[e.ar, np.maximum(d[1], 0)] == 0)
    drive(E, T, pre, mid, post); out = []
    for e in E:
        lg = torch.as_tensor(e.L, device=DEV); log = torch.stack([lg[:, 0], lg[:, 1], e.live_], 2); good = e.good / T; e.save(); del e.live_
        out += [(good[j * n:(j + 1) * n].clone(), v.transpose(0, 1).contiguous()) for j, v in enumerate(cut(log, n))]
    return out
def live(c, w, T, at=None, rng=None, still=None): return live_many([c], [w], T, [at], [rng], [still])[0]
@torch.no_grad()
def lived_many(nets, geness, ths, ws, T=384, split=None):
    """The lives a gradient step learns from: one dict(X, A, F, AL) per lineage, as rear43.lived."""
    cs = [G.Being(net, w.n, g, 'on').bind(th) for net, g, th, w in zip(nets, geness, ths, ws)]; K, n = len(ws), ws[0].n; E = []
    for q, h in enumerate(halves(K, split)):
        e = engine(h.stop - h.start, n, q).load(cs[h], ws[h]); N = e.N; E.append(e)
        e.rec = torch.empty(T, N, 497, device=DEV), torch.empty(T, N, dtype=torch.long, device=DEV), torch.empty(T, N, device=DEV), torch.empty(T, N, dtype=torch.bool, device=DEV)
    def mid(e, t):
        for v, u in zip(e.rec, (e.x, e.a, e.r, e.al)): v[t] = u
    drive(E, T, lambda e, t: None, mid, lambda e, t, d: None); out = []
    for e in E: e.save(); out += [dict(zip(('X', 'A', 'F', 'AL'), v)) for v in zip(*(cut(v, n) for v in e.rec))]; del e.rec
    return out
def lived(net, genes, th, w): return lived_many([net], [genes], [th], [w])[0]
# -------------------------------------------------------------------- worlds with a small arena, and the exam
_xml = W.xml
def small(make, *a, **k):
    """Build a world whose physics scratch memory is 1 MB a life instead of 13 MB (size only; an overflow would raise a MuJoCo warning, checked in overflow())."""
    W.xml = lambda h: _xml(h).replace('<option', '<size memory="1M"/>\n  <option', 1)
    try: return make(*a, **k)
    finally: W.xml = _xml
def overflow(w): return max(int(x.number) for d in w.d for x in d.warning), max(d.maxuse_arena for d in w.d)
@torch.no_grad()
def exam_many(pairs, seed, n=512, beings=None):
    """pairs: [(model, theta), ...] -> per pair (seq [n, 7, 3], alive at the end of the still room [n], meals [n]), as grow41.exam saves them."""
    mk = lambda: [G.being(c0, n, th) for c0, th in pairs]; ws = [small(room, n, seed, 'color') for _ in pairs]; cs = mk(); live_many(cs, ws, 96); seq = [[] for _ in pairs]
    for j in range(7):
        for w in ws: sw.change(w, 'color', seed + 1000 + j)
        for q, (_, l) in zip(seq, live_many(cs, ws, 96)): q.append(torch.stack([l[:, 0, 0], l[:, :, 1].amax(1), l[:, -1, 2]], 1))
    ws = [small(room, n, seed + 5000, 'color') for _ in pairs]; still = live_many(mk(), ws, 384)
    return [(torch.stack(q, 1).cpu().numpy(), l[:, -1, 2].cpu().numpy(), l[:, :, 1].sum(1).cpu().numpy()) for q, (_, l) in zip(seq, still)]
def theta(tag, name):
    import json
    return np.zeros(8) if name == 'zero' else np.array([1, 1, 1, .1, 1, 0, 0, 1.]) if name == 'hand' else np.array(json.loads((G.OUT / f'{tag}.json').read_text())['theta'])
def exam(tag, seed, arms, n=512, out=None):
    c0 = G.model(tag); res = exam_many([(c0, theta(tag, a)) for a in arms], seed, n)
    for name, (s, fix, meals) in zip(arms, res):
        if out is not None: np.savez_compressed(os.path.join(out, f'exam_{tag}_{seed}_{name}.npz'), seq=s, fix=fix, meals=meals)
        print(tag, name, f"refed {100*s[:,:,1].mean():.2f} end {100*s[:,-1,2].mean():.2f} still-room alive {100*fix.mean():.2f}", flush=True)
    return res
