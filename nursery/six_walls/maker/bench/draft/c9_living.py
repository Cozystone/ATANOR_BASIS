# 07:28: a diary of LIVING tables (things and words of the living films, not of the exam), to teach the eye that a thing that was pushed and turned is still the same.
# 07:10: once more, other dice, with the very pieces of the picture (24 x 24) that the eye was given, so that other ways of saying what a thing looks like can be tried as the sheet's address.
# A diary of true tables: what the eye gave at every look, which thing it truly was, what was touched, named, called.  With it any sheet of the ear can be tried afterwards without pictures, and na can see how much one and the same thing changes from look to look.  Whole child as in c4 (body_g5, the ear's sheet wholly heeded, things never met, voices never heard), 20 lives of each of four births, two tables one after another.
import torch; torch.set_num_threads(3)      # asked by the lead 07:29: three threads a bench
import sys, os, time, gc, importlib.util as U, numpy as np, torch
for x_ in gc.get_objects():
    if type(x_).__name__ == 'Renderer':
        try: x_.close(); print('an old drawer shut', flush=True)
        except BaseException as e_: print('could not shut', repr(e_)[:80])
x_ = None; gc.collect(); q_ = U.spec_from_file_location('ear_memory', 'WORK/mouth/ear_memory.py'); Em = U.module_from_spec(q_); q_.loader.exec_module(Em)
import plain_5 as J, infant2 as I; sys.modules.pop('body', None); import body
G_ = globals(); GROWN, DICE, VISITS, n = (G_.get(k, d) for k, d in (('GROWN', 'body_g5.pt'), ('DICE', 37), ('VISITS', 3), ('EACH', 20))); BIRTH = [4283, 4284, 4285, 4286]; M = 4; N = M * n; m = torch.load(body.HERE + GROWN, map_location='cpu', weights_only=False)['n']
B = body.Body(N, DICE, grown=GROWN, who=[i % m for i in range(N)], cap=1, pairs=1); B.frozen = True; OP = 1901858568; p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTH]); g = torch.Generator().manual_seed(DICE); T = B.room('9')
class T2(T):
    def start(s): super().start(); s.said_ = torch.full((s.n,), -1)
    def sense(s): met = s.met.clone(); super().sense(); on = s.sound.abs().sum(1) > 0; s.said_ = torch.where(on, torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met), -1)
    def eff(s, a): s.z_was = s.z.copy(); return super().eff(a)
E = Em.Ear(N); E.heeds[:] = 1000.; ev = lambda x: x.view(M, n, *x.shape[1:]).float(); st, felt, store, D, t0 = J.fresh(M, n, opts=OP), torch.zeros(N, 17), torch.full((N,), .5), [], time.time()
for v in range(VISITS):
    w = T2(N, g, False); w.floor, w.harm, w.room, w.wide, w.store = .2, 1., '#', n, store.clone()
    for t in range(64):
        w.sense(); lk, sto, al, lamp = w.look.clone(), w.store.float().clone(), w.alive.clone(), w.lamp.float(); d = dict(look=lk.numpy().copy(), near=w.near.copy(), order=w.o.numpy().copy(), nb=w.nb.copy(), XY=w.XY.copy(), felt=felt[:, :8].numpy().copy(), said=w.said_.numpy().copy(), lamp=lamp.numpy().copy(), probe=w.probe.numpy().copy(), role=w.role.numpy().copy(), piece=w.C.copy(), pushed=np.stack([w.z[:, 1 + q_:8 + q_] for q_ in B.arms.q], 1).astype(np.float32), film=w.f3.copy(), frame=w.fr.copy(), word=w.word.numpy().copy())
        lg, val, _, st = J.beat(p, ev(lk), ev(sto), ev(lamp), ev(w.sound.float()), ev(felt), st, OP, el=torch.full((M, n), w.took)); lg = E.hear(lg.reshape(N, 4), lk, felt * (lamp <= 0).float()[:, None], w.sound.float(), lamp); a = lg.argmax(1); r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, w.savour.float(), al.float()); D.append(dict(d, act=a.numpy().copy(), e=e.numpy().copy(), hk=E.hk.numpy().copy()))
    store = w.store.float(); c = w.count; print(f"visit {v + 1}: right at a call {c['right'].sum() / c['asked'].sum():.3f} of {int(c['asked'].sum())} (by birth " + ' '.join(f"{c['right'][i * n:i * n + n].sum() / max(1, c['asked'][i * n:i * n + n].sum()):.2f}" for i in range(M)) + f") | {body.tale([c], N)[len('called, meets the right one first '):][:420]} | {time.time() - t0:.0f} s", flush=True)
F_ = body.HERE + f'diary_living_{os.path.basename(GROWN)[:-3]}_{DICE}.npz'; np.savez_compressed(F_, visits=VISITS, **{k: np.stack([d[k] for d in D]) for k in D[0]}); print('written', F_, os.path.getsize(F_) // 1024, 'KB')
