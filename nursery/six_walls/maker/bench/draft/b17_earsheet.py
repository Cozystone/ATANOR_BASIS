# (06:44) the sheet does not write while the lamp is lit; and the hand heeds it as much as children in the home have learnt to (2 to 7, mouth/m1_*.txt), or wholly.
# Lead's question (06:38): rough voices straight into the ear's own memory of the seat of speech (mouth/ear_memory.py: one sheet, look x look -> sound, a fifth a hearing, .999 kept): does it gather them?  Above .8: then no sibling need be reared, the ear gets that one sheet.
# Same chain in codes, four births, words and people never met, another of 60 people at every hearing.  heeds: how much its answer moves the hand (in life learnt from nought by the belly; here set).  'the sheet alone' = at a call the hand follows nothing else.
import sys, time, importlib.util as U, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb, plain_5 as J
q_ = U.spec_from_file_location('ear_memory', S0 + 'mouth/ear_memory.py'); Em = U.module_from_spec(q_); q_.loader.exec_module(Em)
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V8 = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); PER = Rb.table(F.normalize(torch.randn(int(q['word'].max()) + 1, 8, generator=torch.Generator().manual_seed(3)), dim=1)[word], word, who, ok, q['exam_words']); t0 = time.time(); M, n, N, K, A, OP = Rb.M, 80, Rb.M * 80, Rb.K, Rb.A, Rb.OP
class Sheet(Em.Ear):      # the same, any length of sound; mean=True: a true mean of all hearings of a look instead of a fifth each time (what is best to be had of one sheet)
    def __init__(s, n, D=8, fifth=.2): super().__init__(n); s.Q = torch.zeros(n, D, 81); s.FIFTH = fifth
def go(heeds, visits=1, V=V8, wide=None, fifth=.2, carry='all', seed=5, brain='whole', **kw):      # brain: whole | deaf (only the sheet hears) | lot (no brain at all: the hand touches by lot)
    g = torch.Generator().manual_seed(seed); R = type('R', (Rb.Real,), dict(kw, V=V)); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); store = None; out = []; E = Sheet(N, 8 if wide is None else wide[0].shape[2], fifth); E.heeds[:] = heeds
    for v in range(visits):
        w = R(N, g, True); w.floor, w.harm, w.room, w.wide = .2, 1., '9', n; right, ask, alone = torch.zeros(N), torch.zeros(N), torch.zeros(N)
        if v: w.store = store.clone(); st, felt = (J.fresh(M, n, opts=OP), torch.zeros(N, 17)) if carry == 'none' else (st, felt)
        for t in range(64):
            w.sense(); look, sto, al, snd = w.look.clone(), w.store.float().clone(), w.alive.clone(), w.sound.float(); lg, _, _, st = J.beat(Rb.p, W(look), W(sto), W(w.lamp), W(w.sound * (brain != 'deaf')), W(felt), st, OP); lg = lg.reshape(N, A) if brain != 'lot' else torch.rand(N, A, generator=g) * 4; c = w.probe & w.alive if torch.is_tensor(w.alive) else w.probe
            ear = snd if wide is None else wide[0][w.word[w.i, w.said], (w.r(N) * wide[1][w.word[w.i, w.said]]).long()] * (snd.abs().sum(1) > 0).float()[:, None]
            lg = E.hear(lg, look, felt * float(v * 64 + t > 0) * (w.lamp <= 0).float()[:, None], ear, w.lamp.float());      # what sounds while the lamp is lit is the name of the one called, not of what was touched: not written
            a = lg.argmax(1); o = w.o.clone(); food = (w.role == 0).float().argmax(1); alone += (c & (o[w.i, E.hk.argmax(1)] == food)).float(); r, e, *_ = w.step(a); hit = torch.where(e < K, o[w.i, e.clamp(max=2)], -1); right += (c & (hit == food)).float(); ask += c.float(); felt = J.felt_of(look, e, a, w.savour.float(), al.float())
        store = w.store.clone(); s_ = lambda x: x.view(M, n).sum(1); out.append((s_(right) / s_(ask), float(alone.sum() / ask.sum()), int(ask.sum())))
    return out
def say(name, o): print(f'{name:66s} | goes to what feeds ' + ' '.join(f'{float(x):.3f}' for x in o[0][0]) + f'  mean {float(o[0][0].mean()):.3f} | the sheet by itself {o[0][1]:.3f}' + (' | visits ' + ' '.join(f'{float(v[0].mean()):.3f}/{v[1]:.3f}' for v in o) if len(o) > 1 else '') + f' | {time.time() - t0:.0f} s', flush=True)
for h in (0., 3., 5., 7., 1000.): say(f'heeds {h:g}', go(h))
for h in (5., 1000.):
    say(f'heeds {h:g}, deaf', go(h, says='deaf')); say(f'heeds {h:g}, a wrong name at the call', go(h, says='wrong')); say(f'heeds {h:g}, the name without the lamp', go(h, lampon=False)); say(f'heeds {h:g}, a perfect ear', go(h, V=PER)); say(f'heeds {h:g}, things stay', go(h, staying=True)); say(f'heeds {h:g}, three things out of three films', go(h, three=True)); say(f'heeds {h:g}, callers never the namers', go(h, apart=True)); say(f'heeds {h:g}, other dice', go(h, seed=11))
for h in (5., 1000.): say(f'heeds {h:g}, the brain itself hears nothing, only the sheet does', go(h, brain='deaf')); say(f'heeds {h:g}, NO BRAIN: the hand touches by lot, and the sheet', go(h, brain='lot'))
say('no brain, no sheet: the hand by lot', go(0., brain='lot'))
for h in (0., 5., 1000.): say(f'heeds {h:g}, six visits, all goes on', go(h, 6))
say('heeds 5, six visits, the brain emptied at every doorway', go(5., 6, carry='none'))
