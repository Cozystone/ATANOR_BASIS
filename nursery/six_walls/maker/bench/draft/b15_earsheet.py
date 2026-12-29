# Lead's question (06:38): rough voices straight into the ear's own memory of the seat of speech (mouth/ear_memory.py: one sheet, look x look -> sound, a fifth a hearing, .999 kept): does it gather them?  Above .8: then no sibling need be reared, the ear gets that one sheet.
# Same chain in codes, four births, words and people never met, another of 60 people at every hearing.  heeds: how much its answer moves the hand (in life learnt from nought by the belly; here set).  'the sheet alone' = at a call the hand follows nothing else.
import sys, time, importlib.util as U, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb, plain_5 as J
q_ = U.spec_from_file_location('ear_memory', S0 + 'mouth/ear_memory.py'); Em = U.module_from_spec(q_); q_.loader.exec_module(Em)
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V8 = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); PER = Rb.table(F.normalize(torch.randn(int(q['word'].max()) + 1, 8, generator=torch.Generator().manual_seed(3)), dim=1)[word], word, who, ok, q['exam_words']); t0 = time.time(); M, n, N, K, A, OP = Rb.M, 80, Rb.M * 80, Rb.K, Rb.A, Rb.OP
class Sheet(Em.Ear):      # the same, any length of sound; mean=True: a true mean of all hearings of a look instead of a fifth each time (what is best to be had of one sheet)
    def __init__(s, n, D=8, fifth=.2): super().__init__(n); s.Q = torch.zeros(n, D, 81); s.FIFTH = fifth
def go(heeds, visits=1, V=V8, wide=None, fifth=.2, carry='all', seed=5, sheet_on=True, **kw):
    g = torch.Generator().manual_seed(seed); R = type('R', (Rb.Real,), dict(kw, V=V)); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); store = None; out = []; E = Sheet(N, 8 if wide is None else wide[0].shape[2], fifth); E.heeds[:] = heeds
    for v in range(visits):
        w = R(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n; right, ask, alone = torch.zeros(N), torch.zeros(N), torch.zeros(N)
        if v: w.store = store.clone(); st, felt = (J.fresh(M, n, opts=OP), torch.zeros(N, 17)) if carry == 'none' else (st, felt)
        for t in range(64):
            w.sense(); look, sto, al, snd = w.look.clone(), w.store.float().clone(), w.alive.clone(), w.sound.float(); lg, _, _, st = J.beat(Rb.p, W(look), W(sto), W(w.lamp), W(w.sound), W(felt), st, OP); lg = lg.reshape(N, A); c = w.probe & w.alive if torch.is_tensor(w.alive) else w.probe
            ear = snd if wide is None else wide[0][w.word[w.i, w.said], (w.r(N) * wide[1][w.word[w.i, w.said]]).long()] * (snd.abs().sum(1) > 0).float()[:, None]
            lg = E.hear(lg, look, felt * float(v * 64 + t > 0), ear, w.lamp.float()); a = lg.argmax(1); o = w.o.clone(); food = (w.role == 0).float().argmax(1); alone += (c & (o[w.i, E.hk.argmax(1)] == food)).float(); r, e, *_ = w.step(a); hit = torch.where(e < K, o[w.i, e.clamp(max=2)], -1); right += (c & (hit == food)).float(); ask += c.float(); felt = J.felt_of(look, e, a, w.savour.float(), al.float())
        store = w.store.clone(); s_ = lambda x: x.view(M, n).sum(1); out.append((s_(right) / s_(ask), float(alone.sum() / ask.sum()), int(ask.sum())))
    return out
def say(name, o): print(f'{name:66s} | goes to what feeds ' + ' '.join(f'{float(x):.3f}' for x in o[0][0]) + f'  mean {float(o[0][0].mean()):.3f} | the sheet by itself {o[0][1]:.3f}' + (' | visits ' + ' '.join(f'{float(v[0].mean()):.3f}/{v[1]:.3f}' for v in o) if len(o) > 1 else '') + f' | {time.time() - t0:.0f} s', flush=True)
for h in (0., 2., 5., 10., 1000.): say(f'heeds {h:g}', go(h))
say('heeds 1000, three things out of three films', go(1000., three=True)); say('heeds 1000, a perfect ear', go(1000., V=PER)); say('heeds 1000, deaf', go(1000., says='deaf')); say('heeds 1000, a wrong name at the call', go(1000., says='wrong'))
for f in (.1, .35, .5): say(f'heeds 1000, a hearing writes {f}', go(1000., fifth=f))
X = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); X = 1.4 * F.normalize(X, dim=1); rows = [torch.where((word == int(w_)) & ok)[0] for w_ in q['exam_words']]; C128 = torch.zeros(len(rows), max(map(len, rows)), 128); [C128[i, :len(r)].copy_(X[r]) for i, r in enumerate(rows)]; WIDE = (C128, torch.tensor([len(r) for r in rows]))
say('heeds 1000, the sheet hears 128 numbers', go(1000., wide=WIDE)); say('heeds 5, the sheet hears 128 numbers', go(5., wide=WIDE)); say('heeds 1000, 128 numbers, three films', go(1000., wide=WIDE, three=True))
say('heeds 0, six visits, all goes on', go(0., 6)); say('heeds 5, six visits, all goes on', go(5., 6)); say('heeds 1000, six visits, all goes on', go(1000., 6)); say('heeds 5, 128 numbers, six visits, all goes on', go(5., 6, wide=WIDE)); say('heeds 5, six visits, the brain emptied at every doorway', go(5., 6, carry='none'))
