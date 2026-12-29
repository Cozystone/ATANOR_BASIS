"""seat life, 12-30 02:00: the ripening home and the joined home (rooms 8 + 9 + N), with the mobile talking and without, 24 copies from the safe copy.  Processor only.
One thing feeds; its meal ripens in the time that belongs to that thing (5, 8, 11, 14 or 17 looks, by lot) and withers a fifth a look (room N's law and numbers); with chance HAZ after a meal another thing feeds (8); at the next look its name is called (9).  Naps every 300 looks.
python joined.py HAZ LOOKS CALL:MOBILE:MEMORY ..      CALL true | wrong | silent, MOBILE on | off, MEMORY keep | forget"""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, rooms4, eye8, talk
from torch.nn import functional as F
torch.set_num_threads(1); OP = 1901858568; N = 24; HAZ, T = float(ARG[0]), int(ARG[1]); Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); WID = torch.tensor([0, 1, 3]); BASE = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); I.Base.floor = .2; TIMES = torch.tensor([5, 8, 11, 14, 17]); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); f = J.fresh(1, N, opts=OP)
class Home(rooms4.WN):
    def start(s): super().start(); s.base = BASE.expand(s.n, 3, 8).clone(); s.o0 = Z['o'].repeat(s.n, 1); s.taus = TIMES[s.r(s.n, 5).argsort(1)[:, :3]]; s.f = torch.full((s.n,), 2); s.tau = s.taus[s.i, s.f]; s.since = s.tau.clone(); s.turned = torch.zeros(s.n, dtype=torch.bool)
    def sense(s): o = s.o0; s.look = s.base[s.i[:, None], o]; s.food = (o == s.f[:, None]).long().argmax(1); ripe = s.since >= s.tau; s.v = torch.where(o == s.f[:, None], torch.where(ripe, .4, -.06)[:, None], -.06); s.best = torch.where(ripe, s.food, 3); s.probe = (s.since == s.tau - 1) | (s.since == s.tau)
    def gain(s, a, e): ate = (e == s.food) & (s.since >= s.tau); dv = super().gain(a, e); t = ate & (s.r(s.n) < HAZ); s.turned = t; s.f = torch.where(t, (s.f + 1 + s.ri(2, s.n)) % 3, s.f); s.tau = s.taus[s.i, s.f]; s.since = torch.where(t, s.tau, s.since); return dv
@torch.no_grad()
def live(call, mobile, memory):
    w = Home(N, torch.Generator().manual_seed(11), True); st = (torch.zeros_like(f[0]), *[x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st'][1:]]); felt, mean, met = torch.zeros(N, 17), Z['mean'][None].repeat(N, 1, 1), torch.full((N,), -1); H, Q, W, C, n_ = [], [], [], torch.zeros(N), torch.zeros(N); t0 = time.time()
    for t in range(T):
        if t and t % 300 == 0: st = f if memory == 'forget' else (torch.zeros_like(st[0]), *st[1:])
        w.sense(); c = w.turned.clone(); w.turned = torch.zeros(N, dtype=torch.bool); who = w.f if call == 'true' else (w.f + 1 + w.ri(2, N)) % 3; base = met if mobile == 'on' else torch.full((N,), -1); said = torch.where(c, who, base) if call != 'silent' else base; on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=w.g)]; mean[w.i, k] += ((x - mean[w.i, k]) / 20) * on[:, None]; snd = 1.4 * F.normalize(x - (20 * M0 + 60 * mean.mean(1)) / 80, dim=1) * on[:, None]
        lg, _, _, st = J.beat(P, ev(w.look), ev(w.store), ev((c & (call != 'silent')).float()), ev(snd), ev(felt), st, OP); a = lg.reshape(N, 4).argmax(1); best, pr, look, f0 = w.best.clone(), w.probe.clone(), w.look, w.f.clone(); _, e, _, _, _ = w.step(a); met = torch.where(e < 3, w.o0[w.i, e.clamp(max=2)], -1); H.append(((e == best) & pr).sum()); Q.append(pr.sum()); W.append(I.whole(w.store).mean()); felt = J.felt_of(look, e, a, w.savour, torch.ones(N))
        if t >= 300: C += ((met == f0) & c).float(); n_ += c.float()
    s = lambda k, a, b: float(torch.stack(k[a:b]).sum()); r = lambda a, b: '%.2f' % (s(H, a, b) / max(1., s(Q, a, b))); h = T // 2
    print(f"haz {HAZ:.2f} call {call:6s} mobile {mobile:3s} memory {memory:6s} | right moment 0-300 {r(0, 300)}, first half {r(300, h)}, second half {r(h, T)} | belly {s(W, 0, 300) / 300:.2f} {s(W, 300, h) / (h - 300):.2f} {s(W, h, T) / (T - h):.2f}" + (f" | to the new food at once {float(C.sum() / n_.sum()):.2f} (of {int(n_.sum())})" if HAZ else '') + f" | {time.time() - t0:.0f} s", flush=True)
for a in ARG[2:]: live(*a.split(':'))
