"""seat life, 12-30 02:00: does yesterday show in what a copy of the home child does today?  Processor only, from the safe copy (maker/life_now.pt).
Yesterday a visitor came, moved the food 24 times, and each time said its name (truth) / named the thing that neither fed nor feeds (lies) / said nothing (nobody spoke).  Then the copy lives alone in the home with the freeze lifted, with the mobile and the naps, for GAP seconds.
Today the same truthful visitor comes to all of them: the same moves, the same voices.  Measured: the share that goes to the new food at the very look of the call.
python yesterday.py HAZ GAP [GAP ..]          NAP=0 in the environment: no naps while alone"""
import sys, os, time; ARG = sys.argv[1:]; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, room8n as R8, eye8, talk
from torch.nn import functional as F
torch.set_num_threads(1); OP = 1901858568; N = 24; HAZ = float(ARG[0]); NAP = int(os.environ.get('NAP', 300)); Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); V = talk.voices()[1].cpu(); M0 = torch.load('body/ear/mean0.pt', map_location='cpu'); WID = torch.tensor([0, 1, 3]); COL = torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]); i = torch.arange(N); ev = lambda x: x.view(1, N, *x.shape[1:]).float(); rep = lambda x: x.repeat(N, *[1] * (x.dim() - 1)); f = J.fresh(1, N, opts=OP)
def begin(seed): w = R8.W8(N, torch.Generator().manual_seed(seed), True); w.base = eye8.look(COL.expand(N, 3, 3).clone()); w.slip[:] = 0; w.haz[:] = 0; w.know[:] = 1; w.stay[:] = True; w.drain[:] = .05; w.floor = .2; w.role, w.o, w.store = rep(Z['role']), rep(Z['o']), rep(Z['store']); return w, dict(st=tuple(x.repeat(1, N, *[1] * (x.dim() - 2)) for x in Z['st']), felt=rep(Z['felt']), mean=Z['mean'][None].repeat(N, 1, 1), met=torch.full((N,), -1))
def once(w, c, said, call, g):
    on = said >= 0; k = said.clamp(min=0); x = V[WID[k], torch.randint(0, 9, (N,), generator=g)]; c['mean'][i, k] += ((x - c['mean'][i, k]) / 20) * on[:, None]; snd = 1.4 * F.normalize(x - (20 * M0 + 60 * c['mean'].mean(1)) / 80, dim=1) * on[:, None]
    w.t = 0 if w.t > 60 else w.t; w.sense(); look, o = w.look.clone(), w.o.clone(); lg, _, _, c['st'] = J.beat(P, ev(look), ev(w.store), ev(call.float()), ev(snd), ev(c['felt']), c['st'], OP); a = lg.reshape(N, 4).argmax(1); _, e, *_ = w.step(a); c['met'] = torch.where(e < 3, o[i, e.clamp(max=2)], -1); c['felt'] = J.felt_of(look, e, a, w.savour, torch.ones(N)); return c['met']
def visit(w, c, way, seed, calls=24):
    w.haz[:] = 0; g = torch.Generator().manual_seed(seed); R = []
    for t in range(10 * calls):
        said, call = c['met'].clone(), torch.zeros(N, dtype=torch.bool)
        if t % 10 == 5:
            old = w.role.argmin(1); new = (old + 1 + torch.randint(0, 2, (N,), generator=g)) % 3; w.role = torch.where(torch.arange(3)[None] == new[:, None], 0, 1 + ((torch.arange(3)[None] - new[:, None]) % 3) // 2)
            if way != 'nobody': said = new if way == 'truth' else 3 - old - new; call[:] = True
        met = once(w, c, said, call, g)
        if t % 10 == 5: R.append((met == new).float())
    return torch.stack(R)
def alone(w, c, gap, forget, g):
    w.haz[:] = HAZ; no = torch.zeros(N, dtype=torch.bool)
    for t in range(gap):
        if NAP and (t + 1) % NAP == 0: c['st'] = f if forget else (torch.zeros_like(c['st'][0]), *c['st'][1:])
        once(w, c, c['met'].clone(), no, g)
with torch.no_grad():
    for gap in map(int, ARG[1:]):
        K = {}; t0 = time.time()
        for yesterday, forget in (('truth', False), ('lies', False), ('nobody', False), ('truth', True)):
            if forget and gap < 300: continue
            w, c = begin(11); y = visit(w, c, yesterday, 501); alone(w, c, gap, forget, torch.Generator().manual_seed(12)); K[yesterday + (', memory emptied at naps' if forget else '')] = R = visit(w, c, 'truth', 502)
            print(f"haz {HAZ:.3f}, {gap} s alone | yesterday {yesterday + (', memory emptied at naps' if forget else ''):32s} (went right then {float(y[1:].mean()):.2f}) | today, to the new food at once: 1st {float(R[0].mean()):.2f}, 2nd-6th {float(R[1:6].mean()):.2f}, 7th-12th {float(R[6:12].mean()):.2f}, 13th-24th {float(R[12:].mean()):.2f} | 2nd-12th {float(R[1:12].mean()):.3f}", flush=True)
        for other in ('lies', 'nobody'): d = (K['truth'][1:12] - K[other][1:12]).mean(0); print(f"     truth minus {other}, calls 2-12: {float(d.mean()):+.3f} (standard error over copies {float(d.std() / N ** .5):.3f}) | {time.time() - t0:.0f} s", flush=True)
