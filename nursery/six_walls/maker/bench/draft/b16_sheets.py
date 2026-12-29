# The ear's one sheet gathers rough voices: with it the child goes to what feeds .60 instead of .47 (perfect ear .90, wrong name .11, deaf .27).  By itself it is right .62, a mean kept by somebody who knows which thing is which .82.  What does the sheet lose: the looks that overlap (three things in one light), or the step (always a fifth)?
# Many sheets beside one another in the same lives (the hand follows the first), six visits, everything goes on.
import sys, time, importlib.util as U, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb, plain_5 as J
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V8 = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); t0 = time.time(); M, n, N, K, A, OP = Rb.M, 80, Rb.M * 80, Rb.K, Rb.A, Rb.OP; ix = torch.arange(N)
X = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); X = 1.4 * F.normalize(X, dim=1); LN = torch.from_numpy(ln['lines'].astype(np.float32))
n1 = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); two = lambda x: (n1(x)[..., :, None] * n1(x)[..., None, :]).flatten(-2); three_ = lambda x: (two(x)[..., :, None] * n1(x)[..., None, :]).flatten(-2)
class One:
    def __init__(s, name, cells=two, step=.2, centre=False, lam=None, keep=.999, D=8, off=False, count=False): s.name, s.cells, s.step, s.centre, s.lam, s.keep, s.D, s.off, s.count = name, cells, step, centre, lam, keep, D, off, count; c = cells(torch.zeros(1, 8)).shape[1]; s.Q = torch.zeros(N, D, c); s.P = torch.eye(c).expand(N, c, c).clone() / lam if lam else None; s.c = torch.zeros(N, c); s.right = []
    def key(s, x, view): return s.cells(x - view.mean(1) if s.centre and x.dim() == 2 else x - view.mean(1, keepdim=True) if s.centre else x)
    def write(s, felt, before, snd, on):      # felt: the look of what was touched, before: the view it stood in
        u = s.key(felt, before) * on[:, None]; e = snd - (s.Q @ u[..., None])[..., 0]
        if s.lam: Pu = (s.P @ u[..., None])[..., 0]; k = Pu / (1 + (u * Pu).sum(1, keepdim=True)); s.P = s.P - k[:, :, None] * Pu[:, None]; s.P = s.P if s.keep == 1. else torch.where(on[:, None, None] > 0, s.P * (1 + 5 * (1 - s.keep)), s.P)
        elif s.count: k = u / (1 + (s.c * u).sum(1, keepdim=True)).clamp(max=10.); s.c = s.c * s.keep + u
        else: k = s.step * u
        s.Q = s.Q * s.keep + e[:, :, None] * (k * on[:, None])[:, None]
    def ask(s, look, snd):
        own = torch.einsum('ndc,nkc->nkd', s.Q, s.key(look, look)); has = own.norm(dim=2) > .05
        if s.off: m = (own * has[..., None]).sum(1) / has.sum(1, keepdim=True).clamp(min=1); own, snd = own - m[:, None], snd - m
        return torch.where(has, (n1(own) * n1(snd)[:, None]).sum(2), torch.tensor(-.5 if s.off else 0.))
LIST = [One('a tenth a hearing', step=.1), One('a fifth a hearing (as it is)'), One('a twentieth', step=.05), One('a fifth, looks less what is common in view', centre=True), One('a tenth, looks less what is common in view', centre=True, step=.1), One('a tenth, names less what is common to the three', step=.1, off=True), One('a tenth, both', centre=True, step=.1, off=True), One('three looks multiplied, a fifth', cells=three_), One('three looks multiplied, a tenth', cells=three_, step=.1), One('the step falls with hearings of such a look', count=True), One('the same, looks less what is common', count=True, centre=True), One('knows what it knows (gain by certainty, 1)', lam=1.), One('the same (.3)', lam=.3), One('the same (3)', lam=3.), One('the same (1), looks less what is common', lam=1., centre=True), One('the same, and names less what is common', lam=1., centre=True, off=True), One('the same (1), 128 numbers', lam=1., D=128), One('the same (1), 128 numbers, looks less common', lam=1., D=128, centre=True), One('a tenth, 128 numbers', step=.1, D=128)]
g = torch.Generator().manual_seed(5); R = type('R', (Rb.Real,), dict(V=V8)); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); store = None; VISITS = 6; TELL = []; ID = []
for v in range(VISITS):
    w = R(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n; P_ = torch.zeros(N, 3, 8); hits = torch.zeros(len(LIST) + 1); ask = 0.; before = None; rb = torch.zeros(N); ra = torch.zeros(N)
    if v: w.store = store.clone()
    for t in range(64):
        met = w.met.clone(); w.sense(); look, sto, al, snd = w.look.clone(), w.store.float().clone(), w.alive.clone(), w.sound.float(); lg, _, _, st = J.beat(Rb.p, W(look), W(sto), W(w.lamp), W(w.sound), W(felt), st, OP); lg = lg.reshape(N, A); c = w.probe & w.alive; there = ((snd.abs().sum(1) > 0) & (felt[:, :8].abs().sum(1) > 0) & (w.lamp <= 0)).float() * float(before is not None); rec = w.word[ix, w.said]; k_ = (w.r(N) * 1e9).long(); o = w.o.clone(); food = (w.role == 0).float().argmax(1)
        raw128 = X[Rb_X[rec, k_ % V8[1][rec]]] if (Rb_X := V8[2]) is not None else None; raw128 = raw128 * (snd.abs().sum(1) > 0).float()[:, None]
        for j, s in enumerate(LIST):
            y = snd if s.D == 8 else raw128
            if before is not None: s.write(felt[:, :8], before, y, there)
            h = s.ask(look, y); hits[j] += (c & (o[ix, h.argmax(1)] == food)).float().sum(); H0 = h.clamp(min=0) * (w.lamp > 0).float()[:, None] if j == 0 else H0
        k = torch.where(P_.abs().sum(2) > 0, (F.normalize(P_, dim=2) * snd[:, None]).sum(2), torch.tensor(0.)).argmax(1); hits[-1] += (c & (k == food)).float().sum(); up = (there > 0) & (met >= 0); P_[ix[up], met[up]] += snd[up]
        lg[:, :3] += 1000 * H0; a = lg.argmax(1); r, e, *_ = w.step(a); hit = torch.where(e < K, o[ix, e.clamp(max=2)], -1); rb += (c & (hit == food)).float(); ra += c.float(); ask += float(c.sum()); felt = J.felt_of(look, e, a, w.savour.float(), al.float()); before = look
    store = w.store.clone(); TELL.append(hits / ask); s_ = lambda x: x.view(M, n).sum(1); print(f'visit {v + 1}: the child with the first sheet ' + ' '.join(f'{float(x):.3f}' for x in s_(rb) / s_(ra)) + f' | {time.time() - t0:.0f} s', flush=True)
T = torch.stack(TELL, 1)
for name, x in zip([s.name for s in LIST] + ['a mean kept by one who knows which is which'], T): print(f'{name:50s} by itself: first visit {float(x[0]):.3f} | later {float(x[1:].mean()):.3f} | ' + ' '.join(f'{float(y):.3f}' for y in x))
