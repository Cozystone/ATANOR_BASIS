# Is the switched-off body the old one?  s3: one grey level of one picture differed at look 6 (the drawer of pictures is not the same twice?).  Old and new in turn, three times each, sixteen looks.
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
seq = ['body_v6.py', 'body.py'] * 3; R = [live(f, L=16) for f in seq]
def apart(x, y):
    for t, (p, q) in enumerate(zip(x, y)):
        if any(not np.array_equal(p[c], q[c], equal_nan=p[c].dtype.kind == 'f') for c in p if c != 'dice'): return t
    return -1
print('first look at which two runs differ (-1: never), rows and columns old new old new old new'); [print(seq[i][:7], ' '.join(f'{apart(R[i], R[j]):3d}' for j in range(len(R)))) for i in range(len(R))]; sys.modules.pop('body', None)
