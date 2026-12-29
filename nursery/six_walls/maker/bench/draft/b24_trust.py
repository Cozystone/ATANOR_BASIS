# When ear and brain pull apart, asked properly (07:30).  In room 9 a call comes just after everything has turned: at such a call nobody can know better than the caller, so b20's 'known to hurt' was only an old memory that happened to fit.  The real conflict: somebody calls though NOTHING has turned (chat), and names the thing that hurt her a moment ago, and it still does.
# And trust: how strongly the hand follows the ear is not set by us but learnt in this life from what following brought (one number a life, the rule of Rescorla and Wagner: what was felt, less what was expected, times how much the ear had pointed there).
import sys, time, importlib.util as U, numpy as np, torch
src = open('WORK/maker/bench/draft/b20_conflict.py', encoding='utf-8').read(); exec(compile(src[:src.index("class Any(Rb.Real)")], 'head of b20', 'exec'), globals())
q_ = U.spec_from_file_location('maker_sheet', S0 + 'maker/ear/sheet.py'); Sh = U.module_from_spec(q_); q_.loader.exec_module(Sh); ln = np.load(S0 + 'maker/ear/one_ear.npz'); X1 = 1.4 * F.normalize(torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)), dim=1)
class Caller(Rb.Real):
    chat_, true_, hurter = .1, 1., False
    def start(s): super().start(); s.chat = s.chat_; s.fresh, s.pend = torch.zeros(s.n, 3, dtype=torch.bool), torch.zeros(s.n, dtype=torch.bool)
    def sense(s):
        super().sense(); now = s.now; food = (s.role == 0).float().argmax(1); pick = torch.where(s.r(s.n) < s.true_, food, (food + 1 + s.ri(2, s.n)) % 3); pick = (s.role == 2).float().argmax(1) if s.hurter else pick; C, m, X_, F_ = s.V; s.said = torch.where(now, pick, s.said); some = s.sound.abs().sum(1) > 0; w = s.word[s.i, s.said.clamp(min=0)]; k = (s.r(s.n) * m[w]).long(); s.sound = 1.4 * C[w, k] * some[:, None]; s.full = X1[X_[w, k].clamp(min=0)] * some[:, None]
        s.after_turn = now & s.pend; s.pend = s.pend & ~now; s.ask_ = now & s.told[s.i, pick] & (s.t >= 8)
    def step(s, a):
        old, o = s.role.clone(), s.o.clone(); out = super().step(a); e = out[1]; t = e < K; k = o[s.i, e.clamp(max=2)]; s.fresh[s.i[t], k[t]] = True; turned = (old != s.role).any(1); s.fresh[turned] = False; s.pend = s.pend | turned; return out
def go(rule, visits=4, seed=5, own=False, brain=True, **kw):
    g = torch.Generator().manual_seed(seed); R = type('R', (Caller,), dict(V=V8, **kw)); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); store = None; E = Sh.Sheet(N); learn = rule[0] == 'learn'; G = rule[1]; w1 = torch.full((N,), rule[2] if learn else 1.); w0 = torch.full((N,), .3); T = torch.zeros(visits, 2, 2, 3, 2); got = torch.zeros(visits, 2); belly = torch.zeros(visits); tr = []
    for v in range(visits):
        w = R(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n
        if v: w.store = store.clone()
        for t in range(64):
            w.sense(); look, sto, al = w.look.clone(), w.store.float().clone(), w.alive.clone(); was = st; lg, _, _, st = J.beat(Rb.p, W(look), W(sto), W(w.lamp), W(w.sound), W(felt), was, OP)
            if own: lo, *_ = J.beat(Rb.p, W(look), W(sto), W(torch.zeros(N)), W(torch.zeros(N, 8)), W(felt), was, OP); lg = torch.where((w.lamp > 0).view(M, n)[..., None], lo, lg)
            lg = lg.reshape(N, A) if brain else torch.rand(N, A, generator=g) * 4; k = E.hear(look, felt[:, :8] * float(v * 64 + t > 0), w.full, w.lamp.float()); there = (look.abs().sum(2) > 0).float(); kc = (k - (k * there).sum(1, keepdim=True) / there.sum(1, keepdim=True).clamp(min=1)) * there; a = torch.cat([lg[:, :3] + G * w1[:, None] * (kc if learn else k), lg[:, 3:]], 1).argmax(1)
            o, c, named, role, now = w.o.clone(), w.ask_.clone(), w.said.clone(), w.role.clone(), w.now.clone(); fr = w.fresh[ix, named.clamp(min=0)].clone(); ro = role[ix, named.clamp(min=0)]; turn = w.after_turn.clone(); r, e, *_ = w.step(a); hit = torch.where(e < K, o[ix, e.clamp(max=2)], -1); went = hit == named; T[v].index_put_(((~turn).long()[c], fr.long()[c], ro[c], torch.zeros(int(c.sum()), dtype=torch.long)), torch.ones(int(c.sum())), accumulate=True); T[v].index_put_(((~turn).long()[c], fr.long()[c], ro[c], torch.ones(int(c.sum()), dtype=torch.long)), went[c].float(), accumulate=True)
            x = w.savour.float() / .3; got[v] += torch.stack([(x * c).sum(), c.float().sum()])
            if learn: j = now & (e < K) & (kc.abs().sum(1) > .02); kk = kc[ix, e.clamp(max=2)]; er = x - (w0 + w1 * kk); w0 = torch.where(j, w0 + rule[3] * er, w0); w1 = torch.where(j, w1 + rule[4] * er * kk / (.05 + kk * kk), w1)
            felt = J.felt_of(look, e, a, w.savour.float(), al.float()); belly[v] += w.store.float().mean() / 64
        store = w.store.clone(); tr.append(float(w1.mean()))
    return T, got, belly, tr
def say(name, x):
    T, got, belly, tr = x; p = lambda z: f'{float(z[..., 1].sum() / z[..., 0].sum().clamp(min=1)):.2f}' + ('' if z[..., 0].sum() >= 60 else '?'); late = T[1:]
    print(f'{name:66s} | nothing had turned, and she KNOWS the named one feeds {p(T[:, 1, 1, 0])}, does nothing {p(T[:, 1, 1, 1])}, HURTS {p(T[:, 1, 1, 2])} | just turned: feeds {p(T[:, 0, :, 0])}, hurts {p(T[:, 0, :, 2])} | goes to the named one, visit by visit ' + ' '.join(p(T[v]) for v in range(len(T))) + ' | what a call brought her (1 = fed) ' + ' '.join(f'{float(a / b.clamp(min=1)):.2f}' for a, b in got) + f' | full {float(belly.mean()):.2f}' + (f' | trust ' + ' '.join(f'{x_:.2f}' for x_ in tr) if name.startswith('trust') else '') + f' | {time.time() - t0:.0f} s', flush=True)
who = (('any of the three', dict(true_=1 / 3)), ('always what feeds', dict(true_=1.)), ('never what feeds', dict(true_=0.)), ('always what hurts', dict(hurter=True)))
for cn, kw in who:
    print('--- the caller names', cn)
    for h in (0., 5., 10., 20., 1000.): say(f'heeds {h:g}', go(('fixed', h), **kw))
    say('heeds 0, her own mind as if nobody had called', go(('fixed', 0.), own=True, **kw)); say('heeds 5, her own mind', go(('fixed', 5.), own=True, **kw)); say('heeds 10, her own mind', go(('fixed', 10.), own=True, **kw))
    say('trust learnt, trusting at first', go(('learn', 16., 1.2, .05, .1), **kw)); say('trust learnt, faster', go(('learn', 16., 1.2, .1, .25), **kw)); say('trust learnt, faster, her own mind', go(('learn', 16., 1.2, .1, .25), own=True, **kw))
