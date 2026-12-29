# Which roughness does the brain not bear: names that lie near one another, or a name that is never twice the same?  Same chain in codes, one ear, words and people never met, four births.  Beside every line: a mindless nearest mean of the eight numbers heard in that very life.
import sys, time, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb
q = np.load(S0 + 'maker/ear/voices_one.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); unit = lambda x: F.normalize(x, dim=-1); Old = Rb.Real; TAL = torch.zeros(4); t0 = time.time()
C0, m0 = V[0], V[1]; MEAN = unit(torch.stack([C0[i, :int(m0[i])].mean(0) for i in range(len(m0))]))
class R(Old):
    at_touch, at_call, one = 1., 1., False
    def start(s): super().start(); s.P = torch.zeros(s.n, 3, 8); s.firsts = (s.r(s.n, 3) * m0[s.word]).long(); TAL.zero_()
    def sense(s):
        met = s.met.clone(); super().sense(); on = s.sound.abs().sum(1) > 0; now = s.now; w = s.word[s.i, s.said]; x = s.sound / 1.4
        if s.one: x = C0[w, s.firsts[s.i, s.said]] * on[:, None]
        rho = torch.where(now, s.at_call, s.at_touch)[:, None]; x = unit(MEAN[w] + rho * (x - MEAN[w])) * on[:, None]; food = (s.role == 0).float().argmax(1); c = now & s.probe & on & s.alive; had = s.P.abs().sum(2) > 0
        k = torch.where(had, (unit(s.P) * x[:, None]).sum(2), torch.tensor(0.)).argmax(1); TAL.add_(torch.tensor([float((c & (k == food)).sum()), float(c.sum()), float((c & had[s.i, food]).sum()), float((c & had.all(1)).sum())])); up = on & ~now & (met >= 0); s.P[s.i[up], met[up]] += x[up]; s.sound = 1.4 * x
Rb.Real = R
def say(name, **kw): Rb.tell(name, Rb.go(V=V, **kw)); print(f'      no mind, nearest mean of the eight numbers {float(TAL[0] / TAL[1]):.3f} | at {float(TAL[2] / TAL[1]):.2f} of the calls the called one had been named before, at {float(TAL[3] / TAL[1]):.2f} all three | {time.time() - t0:.0f} s', flush=True)
for r in (0., .25, .5, .75, 1.): say(f'roughness {r}', at_touch=r, at_call=r)
say('one saying a life and a thing, always the same', one=True); say('rough when touched, clear at the call', at_call=0.); say('clear when touched, rough at the call', at_touch=0.); say('things stay', staying=True)
