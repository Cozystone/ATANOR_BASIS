# A name heard many times.  In the brain what is heard at a touch is written over what stood there (seat speech found the same in the mouth: with the brain's whole step the name was nearly the LAST sound heard, with a fifth .97 of the names were right).
# So: the sheet of the mouth (what I touched, look x look -> what was said, 128 numbers, each hearing moves it a fifth) stands between ear and brain, and at a touch the brain hears the name AS IT IS KNOWN BY NOW; at a call it hears the raw sound.  Same chain in codes, four births, exam form, words and people never met.
import sys, time, numpy as np, torch
from torch.nn import functional as F
S0 = 'WORK/'; sys.path[:0] = [S0 + 'audit/senses', S0 + 'nursery/body', S0 + 'maker/ear']; import real_brain as Rb, infant2 as I
q = np.load(S0 + 'maker/ear/voices_one.npz'); ln = np.load(S0 + 'maker/ear/one_ear.npz'); word, who = torch.from_numpy(q['word'].astype(int)), torch.from_numpy(q['who'].astype(int)); ok = torch.from_numpy(q['ok'] & np.isin(q['who'], q['exam_people'])); ex = q['exam_words']; X = torch.from_numpy((q['shape'] - ln['mean']).astype(np.float32)); LN = torch.from_numpy(ln['lines'].astype(np.float32)); unit = lambda x: F.normalize(x, dim=-1)
def table(z): rows = [torch.where((word == int(w)) & ok)[0] for w in ex]; C = torch.zeros(len(rows), max(map(len, rows)), z.shape[1]); Xi = torch.full(C.shape[:2], -1); [(C[i, :len(r)].copy_(z[r]), Xi[i, :len(r)].copy_(r)) for i, r in enumerate(rows)]; return C, torch.tensor([len(r) for r in rows]), Xi, torch.where(Xi >= 0, who[Xi.clamp(min=0)], -1)
V = table(unit(X)); Old = Rb.Real
class Ear(Old):
    way, soft = 'raw', .2
    def start(s): super().start(); s.S = torch.zeros(s.n, 128, 64)
    def sense(s):
        met = s.met.clone(); super().sense(); x = s.sound / 1.4; on = x.abs().sum(1) > 0; now = s.now; up = on & ~now & (met >= 0); o = (s.o == met[:, None]).float().argmax(1); lk = s.look[s.i, o]; u = unit((lk[:, :, None] * lk[:, None]).flatten(1)); x = unit(x)
        if s.way != 'raw':
            e = x - torch.einsum('nab,nb->na', s.S, u); s.S = s.S + s.soft * (e[:, :, None] * u[:, None]) * up[:, None, None]; y = unit(torch.einsum('nab,nb->na', s.S, u)); x = torch.where(up[:, None], y, x)
            if s.way == 'and at a call': U = unit((s.look[:, :, :, None] * s.look[:, :, None]).flatten(2)); nm = unit(torch.einsum('nab,nkb->nka', s.S, U)); w = ((nm * x[:, None]).sum(2) * 8).softmax(1); y = unit((nm * w[..., None]).sum(1)); known = (s.S.abs().sum((1, 2)) > 0) & now & on; x = torch.where(known[:, None], y, x)
        s.sound = 1.4 * unit(x @ LN) * on[:, None]
Rb.Real = Ear; t0 = time.time()
def say(name, **kw): Rb.tell(name, Rb.go(V=V, **kw))
say('raw, as the ear gives it'); [say(f'at a touch the name as known by now, a hearing moves it {q_}', way='known', soft=q_) for q_ in (.2, .35, .1)]; say('the same (.2), things stay', way='known', staying=True); say('the same (.2), deaf', way='known', says='deaf'); say('the same (.2), a WRONG name', way='known', says='wrong')
say('and at a call drawn to the names of the things in view', way='and at a call'); say('the same, deaf', way='and at a call', says='deaf')
for name, kw in (('raw', {}), ('known by now', dict(way='known'))): o, _ = Rb.go(visits=4, V=V, staying=True, **kw); print(f'{name:20s} memory and belly go on | visits 1..4: ' + ' '.join(f'{float(v[0].mean()):.3f}' for v in o), flush=True)
print(f'{time.time() - t0:.0f} s')
