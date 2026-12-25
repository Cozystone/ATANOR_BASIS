"""Gate 8 (12-25): the old line's three-dimensional room (cr/tools/avatar/avatar_world.World), copied onto the card so that legs can be reared fast.  Eyes, rules, sizes and prices are the old file's own code; only the pushing of the trunk is written out again (check: python body/room.py).  JUDGING is done in the old room itself."""
import math, torch, numpy as np
import avatar_world as W
DEV = W.DEV; S, BOX, R = W.S, W.BOX, W.R_BODY; C = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEV)
# mass 30 + 3; damping 100; yaw inertia of the trunk's cylinder and the head; neck: head 3 kg, r .12
MASS, IY, IN = 33., .5 * 30 * R * R + .4 * 3 * .12 ** 2 + .05, .4 * 3 * .12 ** 2 + .05; DT, SUB = .02, 5; REST = math.radians(W.REST_PITCH)
@torch.jit.script
def push(q, v, box, a, on, REST: float):
    F_ = 200. * (a == 1); ty = 13. * ((a == 2).float() - (a == 3).float()); tn = torch.stack([(a == 5).float() - (a == 6).float(), (a == 7).float() - (a == 8).float()], 1); touch = torch.zeros(len(q), 4, device=q.device); kv, ky = 0.9411939401248325, 0.9052679751537499; rest = torch.tensor([0., REST], device=q.device); lo = torch.tensor([-1.5707963, -.2617994], device=q.device); hi = torch.tensor([1.5707963, .5235988], device=q.device); live = on.float()[:, None]
    xy, yaw, nk = q[:, :2], q[:, 2], q[:, 3:]; vx, vy, vk = v[:, :2], v[:, 2], v[:, 3:]
    for _ in range(5):
        vt = torch.stack([torch.cos(yaw), torch.sin(yaw)], 1) * (F_ / 100.)[:, None]; vx = vt + (vx - vt) * kv; vy = ty / 5 + (vy - ty / 5) * ky; vk = (vk + .02 * (tn - .3 * (nk - rest)) / 0.06728) / (1 + .01 / 0.06728)
        yaw = yaw + .02 * vy * live[:, 0]; n2 = nk + .02 * vk * live; nk = torch.minimum(torch.maximum(n2, lo), hi); vk = torch.where(nk != n2, torch.zeros_like(vk), vk)
        p = xy + .02 * vx * live; w = p.clamp(.25, 7.0 - .25); hitn = w - p; p = w; near = torch.minimum(torch.maximum(p[:, None], box - .4), box + .4); dd = p[:, None] - near; dist = dd.norm(2, dim=2); inn = ((dist < .25) & (dist > 1e-6)).float(); out = (dd / dist.clamp(min=1e-6)[:, :, None] * ((.25 - dist).clamp(min=0) * inn)[:, :, None]).sum(1); xy = p + out; hitn = hitn + out
        z = hitn.norm(2, dim=1); nn = hitn / z.clamp(min=1e-9)[:, None]; vn = (vx * nn).sum(1).clamp(max=0); vx = vx - vn[:, None] * nn; ang = torch.atan2(-nn[:, 1], -nn[:, 0]) - yaw; f = (z > 0).float() * (F_ - 600 * vn); c, s = torch.cos(ang), torch.sin(ang)
        touch = torch.maximum(touch, torch.stack([f * (c > .5), f * (s < -.5), f * (c < -.5), f * (s > .5)], 1))
    return torch.cat([xy, yaw[:, None], nk], 1), torch.cat([vx, vy[:, None], vk], 1), touch
class Room(W.World):
    def __init__(s, n, seed, dark=32, change=(0, 0)):
        s.n, s.dark, s.box_h, s.t, s.gen = n, dark, W.RB.SPRING_H, 0, torch.Generator(device=DEV).manual_seed(seed); s.drain = W.O.DRAIN * W.DT * W.FRAME * W.BEAT / W.G.TICK; r = lambda *q: torch.rand(*q, generator=s.gen, device=DEV)
        s.role = r(n, 3).argsort(1); s.table = C([W.GAIN, 0., -W.HARM]); s.val = s.table[s.role]; c = r(n, 3, 3); s.col = c / c.amax(2, keepdim=True).clamp(min=1e-3); s.q = torch.zeros(n, 5, device=DEV); s.v = torch.zeros(n, 5, device=DEV); s.box = torch.full((n, 3, 2), -100., device=DEV); s.touch = torch.zeros(n, 4, device=DEV); s.ppos = torch.full((n, 2), -20., device=DEV); s.pon = torch.zeros(n, dtype=torch.bool, device=DEV); s.harm = 1.
        s.q[:, :2] = .6 + r(n, 2) * (S - 1.2); s.q[:, 2] = (r(n) * 2 - 1) * math.pi; s.q[:, 4] = 0.
        for j in range(3): s.place(torch.arange(n, device=DEV), torch.full((n,), j, device=DEV))
        s.store = torch.full((n,), .5, device=DEV); s.alive = torch.ones(n, dtype=torch.bool, device=DEV); s.lo, s.hi = change; s.next = s.when(torch.full((n,), dark, device=DEV)); s.sync()
    def when(s, now): return now + torch.randint(s.lo, s.hi, (s.n,), generator=s.gen, device=DEV) if s.hi else torch.full((s.n,), 10 ** 6, device=DEV)
    def place(s, i, j):
        half, m = BOX, 16; o = torch.arange(3, device=DEV); p = half + .1 + torch.rand(len(i), m, 2, generator=s.gen, device=DEV) * (S - 2 * half - .2)      # sixteen tries at once, the first that is clear of the others and of the body
        far = (((p[:, :, None] - s.box[i][:, None]).abs().amax(3) > BOX + half + .15) | (o == j[:, None])[:, None]).all(2) & ((p - s.q[i, None, :2]).norm(dim=2) > 1.42 * half + R + .15); s.box[i, j] = p[torch.arange(len(i), device=DEV), far.float().argmax(1)]
    def sync(s): s.pos, s.yaw, s.nyaw, s.pitch = s.q[:, :2], s.q[:, 2], s.q[:, 3], s.q[:, 4]; s.gaze = s.yaw + s.nyaw; s.eye = s.pos + W.EYE_FWD * torch.cos(s.pitch)[:, None] * torch.stack([torch.cos(s.gaze), torch.sin(s.gaze)], 1)
    def _body(s): return torch.cat([(s.nyaw / W.YAW_MAX)[:, None], (s.pitch / W.PITCH_MAX)[:, None], torch.tanh(s.touch / 100.)], 1)
    def push(s, a): s.q, s.v, s.touch = push(s.q, s.v, s.box, a, s.alive, REST); s.sync()
    def step(s, a):
        w0 = W.O.whole(s.store); al = s.alive; i = torch.arange(s.n, device=DEV); ch = s.next == s.t
        if s.hi and bool(ch.any()): k = torch.randint(1, 3, (s.n,), generator=s.gen, device=DEV) * ch; s.role = (s.role + k[:, None]) % 3; s.val = s.table[s.role]; s.next = torch.where(ch, s.when(s.next), s.next)
        a = torch.zeros_like(a) if s.t < s.dark else torch.where(al, a, torch.zeros_like(a)); dw, db, _ = s._rays(s.pos, s.yaw[:, None]); dist, k = db[:, :, 0].min(1); hit = (a == 4) & (dist <= W.REACH); kind = torch.where(hit, k, -1); dv = torch.where(hit, s.val[i, k], 0.); dv = torch.where(dv < 0, dv * s.harm, dv)
        j = hit.nonzero()[:, 0]
        if len(j): s.place(j, k[j])
        s.push(a); s.store = (s.store + dv - s.drain * al).clamp(0, 1) * al; died = al & (s.store <= 0); s.alive = al & ~died; s.t += 1; return (W.O.whole(s.store) - w0) * al, kind, died
if __name__ == '__main__':      # the same acts from the same places in both rooms: how far apart do the bodies end
    n = 64; old = W.World(n, 5, dark=0); new = Room(n, 5, dark=0); new.q = C(old.q[:, :5]).clone(); new.box = old.box.clone(); new.role, new.val, new.col = old.role, old.val, old.col; new.sync(); g = torch.Generator(device=DEV).manual_seed(1); a = torch.zeros(n, dtype=torch.long, device=DEV); out = []
    for t in range(60):
        ch = torch.rand(n, generator=g, device=DEV) < .25; a = torch.where(ch, torch.tensor([0, 1, 1, 1, 1, 2, 3, 5, 6, 7, 8], device=DEV)[torch.randint(0, 11, (n,), generator=g, device=DEV)], a); old.step(a); new.step(a); e = (old.pos - new.pos).norm(dim=1); y = ((old.yaw - new.yaw + math.pi) % (2 * math.pi) - math.pi).abs(); out.append((e.median().item(), e.quantile(.9).item(), y.median().item(), (old.nyaw - new.nyaw).abs().median().item(), (old.pitch - new.pitch).abs().median().item(), (old.body()[:, 2:] - new.body()[:, 2:]).abs().mean().item()))
    for t in (0, 4, 9, 19, 39, 59): print('after', t + 1, 'beats: place apart median %.3f m, 9 in 10 under %.3f | trunk %.3f rad | neck %.3f %.3f | touch %.3f' % out[t])
    import time; r = Room(2048, 1); t0 = time.time(); [(r.picture(), r.step(torch.randint(0, 9, (2048,), device=DEV))) for _ in range(100)]; torch.cuda.synchronize(); print('2048 lives, a beat takes ms', round((time.time() - t0) * 10, 1))
