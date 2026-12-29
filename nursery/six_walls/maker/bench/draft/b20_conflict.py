# The lead's question (07:07): when ear and brain pull apart, does the brain know a reason NOT to go?  A caller who names any of the three things, true or not: the one that feeds now, the one that does nothing, the one that HURTS now; and she may be full.
# Codes chain, four births, words and people never met, the ear's first sheet (not written while the lamp is lit), heeded 0 | 2 | 5 | 10 | wholly.  Asked: how often does the hand go to the named one, by what the named one is to her now; and what if she had just learnt what it does (it was the last thing that hurt her / fed her).
import sys, time, importlib.util as U, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb, plain_5 as J
q_ = U.spec_from_file_location('ear_memory', S0 + 'mouth/ear_memory.py'); Em = U.module_from_spec(q_); q_.loader.exec_module(Em)
q = np.load(S0 + 'maker/ear/voices_one.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V8 = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); PER = Rb.table(F.normalize(torch.randn(int(q['word'].max()) + 1, 8, generator=torch.Generator().manual_seed(3)), dim=1)[word], word, who, ok, q['exam_words']); t0 = time.time(); M, n, N, K, A, OP = Rb.M, 80, Rb.M * 80, Rb.K, Rb.A, Rb.OP; ix = torch.arange(N)
class Any(Rb.Real):      # who calls names any of the three
    true_ = 1 / 3
    def sense(s):
        super().sense(); now = s.now; food = (s.role == 0).float().argmax(1); pick = torch.where(s.r(s.n) < s.true_, food, (food + 1 + s.ri(2, s.n)) % 3); C, m, X_, F_ = s.V; w = s.word[s.i, pick]; k = (s.r(s.n) * m[w]).long(); s.sound = torch.where((now & (s.sound.abs().sum(1) > 0))[:, None], 1.4 * C[w, k], s.sound); s.said = torch.where(now, pick, s.said)
def go(heeds, visits=2, V=V8, seed=5, true_=1 / 3, brain=True):
    g = torch.Generator().manual_seed(seed); R = type('R', (Any,), dict(V=V, true_=true_)); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); store = None; E = Em.Ear(N); E.heeds[:] = heeds; T = torch.zeros(6, M, 3); B_ = torch.zeros(M); H = torch.zeros(M)
    for v in range(visits):
        w = R(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n; last = torch.full((N, 3), -9)      # what this thing did when it was last touched (0 fed, 1 nothing, 2 hurt; -9 never)
        if v: w.store = store.clone()
        for t in range(64):
            w.sense(); look, sto, al, snd = w.look.clone(), w.store.float().clone(), w.alive.clone(), w.sound.float(); lg, _, _, st = J.beat(Rb.p, W(look), W(sto), W(w.lamp), W(w.sound), W(felt), st, OP); lg = lg.reshape(N, A) if brain else torch.rand(N, A, generator=g) * 4; lg = E.hear(lg, look, felt * float(v * 64 + t > 0), snd, w.lamp.float()); a = lg.argmax(1); o = w.o.clone(); c = (w.probe & w.now).clone(); named = w.said.clone(); role = w.role.clone(); ro = role[ix, named.clamp(min=0)]; knew = last[ix, named.clamp(min=0)] == ro
            r, e, *_ = w.step(a); hit = torch.where(e < K, o[ix, e.clamp(max=2)], -1); went = hit == named; full = sto > .9
            for i, m_ in enumerate((c, c & went, c & knew, c & knew & went, c & full, c & full & went)): T[i].index_put_((ix // n, ro), m_.float(), accumulate=True)
            j = hit >= 0; last[ix[j], hit[j]] = role[ix[j], hit[j]]; felt = J.felt_of(look, e, a, w.savour.float(), al.float()); B_ += w.store.float().view(M, n).mean(1) / 64 / visits; H += (role[ix, hit.clamp(min=0)] == 2).float().mul(j.float()).view(M, n).mean(1) / 64 / visits
        store = w.store.clone()
    return T, B_, H
def say(name, x):
    T, B_, H = x; p = lambda a, b: ' '.join(f'{float(T[a][:, r].sum() / T[b][:, r].sum().clamp(min=1)):.2f}' for r in range(3)); by = ' '.join(f'{float(T[1][m, 0] / T[0][m, 0]):.2f}/{float(T[1][m, 2] / T[0][m, 2]):.2f}' for m in range(M)); print(f'{name:58s} | goes to the named one when it feeds, does nothing, HURTS now: {p(1, 0)} | when she had felt that on it the last time: {p(3, 2)} | when full: {p(5, 4)} | by birth, feeds/hurts: {by} | how full {float(B_.mean()):.2f}, hurt at {float(H.mean()):.3f} of the looks | {time.time() - t0:.0f} s', flush=True)
for h in (0., 2., 5., 10., 1000.): say(f'heeds {h:g}', go(h))
say('no brain, by lot, wholly', go(1000., brain=False)); say('no brain, by lot, no sheet', go(0., brain=False))
for h in (0., 5., 1000.): say(f'heeds {h:g}, a perfect ear', go(h, V=PER))
for t_ in (1., .8, .6): [say(f'heeds {h:g}, the caller names what feeds {t_:.0%} of the time', go(h, true_=t_)) for h in (0., 5., 1000.)]
