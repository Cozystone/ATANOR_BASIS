"""The childhood form of the fast rooms, looked at from outside: how often lamp and bell turn, whether the hands stay in a lawless childhood, whether a land lasts, how many doors a life has.   python tmp/voyage/check_childhood.py"""
import sys; sys.path.insert(0, 'fast5'); sys.argv = sys.argv[:1]
import torch, engine as E; from engine import *
M = 4; n = 400; T = 128; th = born(range(1, M + 1)); opts = torch.zeros(M, dtype=torch.int32, device=DEV); form = torch.zeros(M, 4, dtype=torch.int32, device=DEV); form[1, 1] = 1 << 24; form[2, 2] = 40 << 8; form[3, 1] = 1 << 24; form[3, 2] = 40 << 8
z = live(th, rooms([{'V': n}] * M), 7, RECORD, opts=opts, form=form, gap=1., span=float(T), T=T, floor=.2, hunger=torch.ones(M, len(KINDS), device=DEV)); X = z[0]; X = X.view(M, T, n, NX)
lamp = X[..., 33]; snd = X[..., 24:32]; look = X[..., :24].view(M, T, n, 3, 8); act = X[..., 34 + 8 + A:34 + 8 + 2 * A]; end = X[..., 34 + 8:34 + 8 + A]
for m, nm in enumerate(('plain', 'lawless', 'lively lamp', 'lawless, lively lamp')):
    turn = (lamp[m, 1:] != lamp[m, :-1]).float(); bell = ((snd[m, 1:] - snd[m, :-1]).abs().sum(2) > 1e-4).float(); per = turn.mean(0); a = act[m, 1:].argmax(2); e = end[m, 1:].argmax(2); on = act[m, 1:].sum(2) > 0; led = torch.zeros(n, A, A, device=DEV)
    for t in range(T - 1): led[torch.arange(n, device=DEV), a[t], e[t]] += on[t].float()
    many = ((led > 0).sum(2) > 1).any(1).float().mean(); S_ = look[m]; seen = (S_[1:, :, :, None] - S_[:-1, :, None]).abs().sum(4).min(3)[0].min(2)[0] > 1e-4; crossed = (led[:, 0, 0] == 0).float().mean()
    print(f'{nm:22s} lamp turns {float(turn.mean()):.3f} bell {float(bell.mean()):.3f} a second | lives whose lamp turns in more than a quarter of the seconds {float((per > .25).float().mean()):.2f} | lives in which one act led to two different ends {float(many):.3f} | doors a life {float(seen.float().sum(0).mean()):.1f}')
