# Where does the whole line lose: in the ear, or in what becomes of a name heard many times?  (heard from 4 to 8 people a name is known at .78-.81 by a mean of eight numbers, .82-.85 by a mean of 128, many_hearings.py; the child gets .47, with a perfect ear .72.)
# The same chain in codes (four births, exam form, uncut words, 17 words and 60 people never met), and between the ear and the brain a TRACE OF WHAT WAS HEARD: every sound of 128 numbers is laid over the others in one sheet (128 x 128, no places, no list), and what comes in is heard through that sheet: it is drawn to what was heard before.  Newborn at the beginning of each life.
import sys, time, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses', S0 + 'nursery/body', S0 + 'maker/ear']; import real_brain as Rb, infant2 as I
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); ex = q['exam_words']; X = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); LN = torch.from_numpy(ln['lines'].astype(np.float32)); unit = lambda x: F.normalize(x, dim=-1)
def table(z): rows = [torch.where((word == int(w)) & ok)[0] for w in ex]; C = torch.zeros(len(rows), max(map(len, rows)), z.shape[1]); Xi = torch.full(C.shape[:2], -1); [(C[i, :len(r)].copy_(z[r]), Xi[i, :len(r)].copy_(r)) for i, r in enumerate(rows)]; return C, torch.tensor([len(r) for r in rows]), Xi, torch.where(Xi >= 0, who[Xi.clamp(min=0)], -1)
V = table(unit(X)); Old = Rb.Real; TALLY = {}
class Ear(Old):
    way, fade, lines_ = 'none', 0., LN
    def start(s): super().start(); s.M = torch.zeros(s.n, 128, 128); s.P = torch.zeros(s.n, 3, 128); s.S = torch.zeros(s.n, 128, 64); s.tal = torch.zeros(3)
    def sense(s):
        met = s.met.clone(); super().sense(); x = s.sound / 1.4; on = x.abs().sum(1) > 0; now = s.lamp > 0 if s.lampon else s.now; x = unit(x); up = (on & ~now & (met >= 0)); food = (s.role == 0).float().argmax(1)
        c = now & s.probe & on; k = (unit(s.P) * x[:, None]).sum(2).argmax(1); s.tal += torch.tensor([float((c & (k == food)).sum()), float(c.sum()), 0.]); TALLY[s.way] = s.tal; i = s.i[up]; s.P[i, met[up]] += x[up]
        if s.way.startswith('laid'):      # every sound over the others, one sheet
            s.M = s.M * (1 - s.fade * on.float())[:, None, None] + x[:, :, None] * x[:, None] * on[:, None, None]; y = torch.einsum('nab,nb->na', s.M, x)
            if s.way == 'laid twice': y = torch.einsum('nab,nb->na', s.M, unit(y))
            x = torch.where(on[:, None], unit(y), x)
        if s.way == 'by the thing':      # the sheet of the mouth: what I touched <-> what was said, read there and back
            o = (s.o == met[:, None]).float().argmax(1); lk = s.look[s.i, o]; u = unit((lk[:, :, None] * lk[:, None]).flatten(1)); e = x - torch.einsum('nab,nb->na', s.S, u); s.S = s.S + .2 * (e[:, :, None] * u[:, None]) * up[:, None, None]; back = torch.einsum('nab,na->nb', s.S, x); y = torch.einsum('nab,nb->na', s.S, back); x = torch.where((on & (y.norm(dim=1) > 1e-6))[:, None], unit(unit(y) + .3 * x), x)
        s.sound = 1.4 * unit(x @ s.lines_) * on[:, None]
Rb.Real = Ear; t0 = time.time()
def say(name, **kw): Rb.tell(name, Rb.go(V=V, **kw)); t = TALLY[kw.get('way', 'none')]; print(f'      no mind, the nearest mean of the names heard in this life: {float(t[0] / t[1]):.3f} | {time.time() - t0:.0f} s', flush=True)
say('as the ear gives it (eight straight lines)'); say('heard through one sheet of all that was heard', way='laid'); say('the same, there and back twice', way='laid twice'); say('one sheet, each hearing fades it by a tenth', way='laid', fade=.1); say('through the sheet of things and names', way='by the thing')
say('   one sheet, deaf', way='laid', says='deaf'); say('   one sheet, a WRONG name at the call', way='laid', says='wrong'); say('   one sheet, things out of three films', way='laid', three=True); say('   one sheet, callers never the namers', way='laid', apart=True)
