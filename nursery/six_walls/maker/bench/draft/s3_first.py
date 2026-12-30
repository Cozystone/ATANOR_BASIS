# Where does the switched-off body leave the old one?  Old, old again, new: twelve lives, twelve looks; the first look and the column that differ.
import sys, gc, time, importlib.util, numpy as np, torch, infant2 as I; torch.set_num_threads(3); HD = 'WORK/maker/hand/'
def shut():
    for x_ in gc.get_objects():
        if type(x_).__name__ == 'Renderer':
            try: x_.close()
            except BaseException as e_: print('could not shut', repr(e_)[:80])
    gc.collect()
def live(file, N=12, L=12):
    shut(); sys.modules.pop('body', None); sp = importlib.util.spec_from_file_location('body', HD + file); body = importlib.util.module_from_spec(sp); sp.loader.exec_module(body); m = torch.load(HD + 'body_g5.pt', map_location='cpu', weights_only=False)['n']; B = body.Body(N, 71, grown='body_g5.pt', who=[i % m for i in range(N)], cap=1, pairs=1); B.frozen = True; B.mend = B.wear = True
    T = B.room('9'); g = torch.Generator().manual_seed(71); w = T(N, g, True); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', N, torch.full((N,), .5); rec = []
    for t in range(L):
        w.sense(); a = torch.randint(0, 3, (N,), generator=g); row = dict(role=w.role.numpy().copy(), cloth=np.stack([x.astype(np.int64).sum() for x in w.lap]) if hasattr(w.lap[0], 'astype') else np.zeros(N), film=w.f3.copy(), frame=w.fr.copy(), picture=w.X.reshape(N, -1).astype(np.int64).sum(1), stand=w.z.copy(), XY=w.XY.copy(), near=w.near.copy(), look=w.look.numpy().copy(), a=a.numpy().copy()); r, e, *_ = w.step(a); row.update(after=w.z.copy(), e=e.numpy().copy(), off=B.off.copy(), dice=np.array([hash(str(B.r.bit_generator.state)) % 10**9])); rec.append(row)
    return rec
R = {k: live(f) for k, f in (('old', 'body_v6.py'), ('old again', 'body_v6.py'), ('new', 'body.py'))}
for k in ('old again', 'new'):
    for t, (x, y) in enumerate(zip(R['old'], R[k])):
        d = {c: float(np.nanmax(np.abs(x[c].astype(float) - y[c].astype(float)))) for c in x if not np.array_equal(x[c], y[c], equal_nan=x[c].dtype.kind == 'f')}
        if d: print(k, '| first apart at look', t, d); break
    else: print(k, '| the same to the last number')
sys.modules.pop('body', None)
