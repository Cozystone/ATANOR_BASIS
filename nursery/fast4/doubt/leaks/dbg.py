import re
src = open('t1_check.py', encoding='utf-8').read().split("files = [f'out/snap")[0]
exec(src)
X, a, LP, V, R, mk, end, hand, DT, FE = Z['out']['1']; m = 0; sd = torch.load(f'out/snap/tp_ADGHKNPR_{bs[m]}_u600.pt', weights_only=True)
print({k: tuple(v.shape) for k, v in sd.items()})
ps = {k: v[None].double() for k, v in sd.items()}
for k, z in (('after.weight', (P, 24)), ('gain.weight', (128, H)), ('rest.key', (P,)), ('rest.where', (128,))): ps.setdefault(k, torch.zeros(1, *z, dtype=dbl))
n = a.shape[2]; me = Mine(sd, int(op[m])); me.born(n); st = PL.fresh(1, n, dbl, int(op[m])); el = torch.ones(1, n, dtype=dbl)
x = X[m, 0].double(); lg, val, _, st = PL.beat(ps, x[None, :, :24].view(1, n, 3, 8), x[None, :, 32], x[None, :, 33], x[None, :, 24:32], x[None, :, 34:], st, int(op[m]), el); w2, v2 = me.look(x, el[0])
print('core', float((st[0][0] - me.h).abs().max()), 'S1', float((st[1][0][:, :Q] - me.S1).abs().max()), 'S2', float((st[1][0][:, Q:] - me.S2).abs().max()), 'wish', float((lg[0] - w2).abs().max()), 'worth', float((val[0] - v2).abs().max()))
