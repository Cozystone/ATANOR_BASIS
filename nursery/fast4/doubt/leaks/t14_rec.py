from kit import *
bs = list(range(4271, 4287)); th, op = brains(bs); n = 220; out = {}
for nm, o in (('by the second', op), ('whole', op & ~STRONG)):
    z = livex(th, rooms([{'N': n}] * 16), 1600, gap=-1., T=168, opts=o, state=True); X, H, DT, mk = z['X'], z['H'], z['DT'], z['mk']; al = (mk & 1) > 0; bite = (X[:, 1:, :, 50] > 0) & al[:, 1:] & al[:, :-1]; i = bite.nonzero()
    out[nm] = dict(x=X[i[:, 0], i[:, 1] + 1, i[:, 2]].cpu(), h=H[i[:, 0], i[:, 1] + 1, i[:, 2]].cpu(), dt=DT[i[:, 0], i[:, 1], i[:, 2]].cpu(), life=(i[:, 0] * n + i[:, 2]).cpu(), infant=i[:, 0].cpu()); del z, X, H, DT, mk
torch.save(out, MINE / 't14.pt'); print({k: v['x'].shape[0] for k, v in out.items()}, f'{torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
