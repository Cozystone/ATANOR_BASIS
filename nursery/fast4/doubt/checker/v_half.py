"""checker, room H: how much easier are the exam's whole words than words said as in the reared lives (in half of the scenes only one of the two words)?  Exam form, one look a second, same lives twice.
   python v_half.py N SEED"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
N, SEED = int(argv[1]), int(argv[2]); I_ = S5.I; ALL = (I_.SAY1[:, None] + I_.SAY2[None]).reshape(36, -1).float(); g = torch.Generator().manual_seed(SEED + 1)
class Half(Infant):
    """half of the scenes (eight seconds each) say only one of the two words, which one by lot"""
    def __init__(s, n, *a, **k): super().__init__(n, *a, **k); s.at = torch.zeros(n); s.first = True; s.cut = (torch.rand(n, 12, generator=g) < .5).long() * (1 + torch.randint(0, 2, (n, 12), generator=g))
    def act(s, x, el):
        if not s.first: s.at = s.at + el
        s.first = False; k = (s.at / 8 + 1e-4).long().clamp(max=11); c = s.cut[s.i, k]; snd = x[:, 24:32]; d = ((snd[:, None] - ALL[None]) ** 2).sum(2); q = d.argmin(1); heard = snd.abs().sum(1) > 1e-6; assert not bool(heard.any()) or float(d.amin(1)[heard].max()) < 1e-6
        y = x.clone(); y[:, 24:32] = torch.where((c == 1)[:, None], I_.SAY1[q // 6].float(), torch.where((c == 2)[:, None], I_.SAY2[q % 6].float(), snd)) * heard[:, None]; return super().act(y, el)
a, b = [], []
for w in range(4271, 4287): a.append(right(infant(w), 'H', N, SEED + w)[0]); b.append(right(infant(w, cls=Half), 'H', N, SEED + w)[0]); print(w, round(a[-1], 3), round(b[-1], 3), flush=True)
a, b = torch.tensor(a), torch.tensor(b); print('whole words %.3f, half of the scenes half said %.3f, difference %.3f (se over infants %.3f)' % (a.mean(), b.mean(), (a - b).mean(), (a - b).std() / 4))
