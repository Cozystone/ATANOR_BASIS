# is the .025 in grown brains a slip or the ordinary growth of rounding? three ways of the old code against each other and against twice the precision
import torch, engine as E
from engine import *
F.FIRM = FIRM; old = [str(x) for x in sorted((HERE.parent / 'out').glob('inffullplain-corr_ADGHKNPR_10*.pt'))]; th = load(old)
kinds = rooms([{k: 40 for k in KINDS}] * 2); X, a, LP, V, R, mk, end, _ = live(th, kinds, 9); al = (mk & 1).float(); M, T, n = a.shape
def run(th, X, step):
    p = named(th); f = lambda Y: (Y[..., :24].reshape(*Y.shape[:3], 3, 8), Y[..., 32:34], Y[..., 34:], Y[..., 24:32]); h = torch.zeros(2, n, F.HID['corr'], device=DEV, dtype=th.dtype)
    with torch.no_grad():
        if not step: _, lg, v, _ = F.fwd('corr', p, *f(X), h)
        else:
            lg, v = [], []
            for t in range(T): h, l, q, _ = F.fwd('corr', p, *f(X[:, t:t + 1]), h); lg.append(l); v.append(q)
            lg, v = torch.cat(lg, 1), torch.cat(v, 1)
    return lg.log_softmax(3).gather(3, a.long()[..., None])[..., 0], v
A1, B1 = run(th, X, False); A2, B2 = run(th, X, True); A3, B3 = run(th.double(), X.double(), True)
d = lambda x, y: f'largest {float(((x - y).abs() * al).max()):.5f}, middle {float((x - y).abs()[al > 0].median()):.7f}'
print('old one stroke / old beat by beat:', d(A1, A2)); print('old one stroke / double:          ', d(A1, A3)); print('old beat by beat / double:        ', d(A2, A3)); print('new / double:                     ', d(LP, A3)); print('worth: old / double', d(B1, B3), '| new / double', d(V, B3))
