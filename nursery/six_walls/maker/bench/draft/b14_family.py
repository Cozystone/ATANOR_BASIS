# An infant hears its first words from a few people (at 7.5 months it does not yet know a word again out of a strange mouth, at 10.5 it does: Houston & Jusczyk 2000).  Our exam: another of 60 people at every hearing.  How is it in a FAMILY of 1, 2, 4, 8 voices (each says a word always the same way: every one of these people was recorded once a word)?  And: named by the family, called by a stranger.
import sys, time, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses']; sys.modules.pop('real_brain', None); import real_brain as Rb
q = np.load(S0 + 'maker/ear/voices_one.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); V = Rb.table(torch.from_numpy(q['z']).float(), word, who, ok, q['exam_words']); unit = lambda x: F.normalize(x, dim=-1); Old = Rb.Real; TAL = torch.zeros(4); t0 = time.time(); C0, X0, F0 = V[0], V[2], V[3]; P0 = torch.from_numpy(q['exam_people'].astype(int)); AT = torch.full((len(C0), int(who.max()) + 1), -1); [AT[i].__setitem__(int(F0[i, k]), k) for i in range(len(C0)) for k in range(F0.shape[1]) if F0[i, k] >= 0]
class R(Old):
    fam, stranger = 0, False
    def start(s): super().start(); s.P = torch.zeros(s.n, 3, 8); s.people = P0[s.r(s.n, len(P0)).argsort(1)[:, :max(1, s.fam)]]; TAL.zero_()
    def sense(s):
        met = s.met.clone(); super().sense(); on = s.sound.abs().sum(1) > 0; now = s.now; w = s.word[s.i, s.said]; x = s.sound / 1.4
        if s.fam:
            who_ = s.people[s.i, s.ri(s.fam, s.n)]; k = AT[w, who_]; y = C0[w, k.clamp(min=0)]; use = on & (k >= 0) & ~(s.stranger & now); x = torch.where(use[:, None], y, x)
        food = (s.role == 0).float().argmax(1); c = now & s.probe & on & s.alive; had = s.P.abs().sum(2) > 0; k = torch.where(had, (unit(s.P) * x[:, None]).sum(2), torch.tensor(0.)).argmax(1); TAL.add_(torch.tensor([float((c & (k == food)).sum()), float(c.sum()), 0., 0.])); up = on & ~now & (met >= 0); s.P[s.i[up], met[up]] += x[up]; s.sound = 1.4 * x
Rb.Real = R
def say(name, **kw):
    a, b = zip(*[(Rb.go(V=V, seed=d, **kw)[0][0][0], float(TAL[0] / TAL[1])) for d in (5, 11, 17)]); a = torch.stack(a).mean(0); print(f'{name:50s} goes to what feeds ' + ' '.join(f'{float(x):.3f}' for x in a) + f'  mean {float(a.mean()):.3f} | no mind, nearest mean {np.mean(b):.3f} | {time.time() - t0:.0f} s', flush=True)
for f in (1, 2, 4, 8, 0): say(f'a family of {f} voices' if f else 'another of 60 people at every hearing', fam=f)
say('named by a family of 4, called by a stranger', fam=4, stranger=True); say('named by one voice, called by a stranger', fam=1, stranger=True); say('a family of 4, deaf', fam=4, says='deaf')
