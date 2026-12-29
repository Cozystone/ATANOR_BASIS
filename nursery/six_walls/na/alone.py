# seat na, 12-30: my own check of two lines in 3_agreement.md.  Copies of a saved life only, processor only; nothing of the home is touched.
# (1) the first true calls straight after the four days, with the child's own memory and with an empty one: does it still KNOW the names, or does it pick them up while being called?
# (2) after a visit (24 moves, nine looks apart, half of them with the true name) and T quiet looks: the first true calls.
# At a true call the named thing is one of the two that did not feed.  named / other / stayed at the old food / rested; and the lean: how often the pull towards the named one is stronger than towards the other one, whether or not it gets up (.50 = knows no name).
import sys, torch; sys.path[:0] = ['fast9', '.', 'body']; N, LIFE, SEED = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); BR = sys.argv[4:]; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as f_
assert I.DEV == 'cpu', I.DEV
OP = 1901858568; WID = torch.tensor([0, 1, 3]); torch.set_num_threads(6); i = torch.arange(N); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); ev = lambda x: x.view(1, N, *x.shape[1:]).float()
class Life:
    def __init__(s, brain, own, seed):
        z = torch.load(LIFE, map_location='cpu', weights_only=False); s.p = J.load([brain]); s.g = torch.Generator().manual_seed(seed); w = s.w = R8.W8(N, s.g, True); w.base = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]).expand(N, 3, 3).clone())
        w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2; rep = lambda x: x.repeat(N, *[1] * (x.dim() - 1)); w.role, w.o, w.store = rep(z['role']), rep(z['o']), rep(z['store'])
        s.st = tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in z['st']) if own else J.fresh(1, N, opts=OP); s.felt = rep(z['felt']); s.mean = z['mean'][None].repeat(N, 1, 1); s.heard = torch.tensor(z['heard']).float()[None].repeat(N, 1); s.met = torch.full((N,), -1)
    @torch.no_grad()
    def look(s, move=False, name=False):
        w, g = s.w, s.g; said = s.met.clone(); call = torch.zeros(N); old = w.role.argmin(1); new = (old + 1 + torch.randint(0, 2, (N,), generator=g)) % 3; third = 3 - old - new
        if move: d = (torch.arange(3)[None] - new[:, None]) % 3; w.role = torch.where(d == 0, 0, 1 + d // 2)
        if name: said = new; call[:] = 1
        on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g)]; s.heard[i, k] += on.float(); s.mean[i, k] += (x - s.mean[i, k]) / s.heard[i, k].clamp(1, 20)[:, None] * on[:, None]; x = x - (20 * M0 + 60 * s.mean.mean(1)) / 80; snd = 1.4 * f_.normalize(x, dim=1) * on[:, None]
        w.t = 0 if w.t > 60 else w.t; w.sense(); o = w.o.clone(); lk = w.look.clone(); al = w.alive.clone(); lg, _, _, s.st = J.beat(s.p, ev(w.look), ev(w.store), ev(call), ev(snd), ev(s.felt), s.st, OP); lg = lg.reshape(N, 4); r, e, *_ = w.step(lg.argmax(1)); s.felt = J.felt_of(lk, e, lg.argmax(1), w.savour, al); s.met = torch.where(e < 3, o[i, e.clamp(max=2)], -1)
        at = lambda c: lg[i, (o == c[:, None]).int().argmax(1)]; q = lambda b: b.float().mean().item()
        return q(s.met == new), q(s.met == third), q(s.met == old), q(s.met < 0), q(at(new) > at(third))
def ask(h, n):
    out = []
    for _ in range(n):
        out.append(h.look(True, True))
        for _ in range(3): h.look()
    return out
say = lambda out: ' | '.join('%.2f %.2f %.2f %.2f lean %.2f' % x for x in out)
print('each call: named other stayed rested, lean.   copies', N, 'life', LIFE.split('/')[-1], 'seed', SEED, flush=True)
for b in BR:
    nm = b.split('/')[-1].split('_yIL')[0]
    for own in (True, False):
        h = Life(b, own, SEED)
        for _ in range(8): h.look()
        print(f"{nm:6s} {'own four days' if own else 'empty memory '}, no visit       ", say(ask(h, 5)), flush=True)
    for T in (0, 290):
        h = Life(b, True, SEED + 1); order = torch.randperm(24, generator=torch.Generator().manual_seed(SEED)).tolist()
        for q in order:
            h.look(True, bool(q % 2))
            for _ in range(8): h.look()
        for _ in range(T): h.look()
        print(f"{nm:6s} own four days, a visit, {T:3d} alone", say(ask(h, 3)), flush=True)
