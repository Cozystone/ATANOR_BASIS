"""ear_image_test.py: 1. ear_image.py against the numpy life it was made after (TRACE of half2_np.py)     python ear_image_test.py trace FILE.npz BIRTH
2. the torch child with that ear in the half-seen home (home_half.py), through one_child.py as it stands     python ear_image_test.py walk LIVES LOOKS SEED     env WAYS='learnt given seen none' BIRTHS='4286 4283 4284 4285' HOME_=ⓥ RAW=0|1 LAMP=ours|hers"""
import os, sys, time; ARG = sys.argv[1:]; E = os.environ.get; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; S_ = 'WORK/'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S_ + 'life_home/rooms', S_ + 'life_home']; sys.argv = ['x', '-']; sys.stdout.reconfigure(encoding='utf-8')
import torch, types, numpy as np, plain_5 as J, infant2 as I, importlib.util as U; from infant2 import DEV, K
def mod(name, path): q = U.spec_from_file_location(name, path); m = U.module_from_spec(q); sys.modules[name] = m; q.loader.exec_module(m); return m
Ei = mod('ear_image', S_ + 'mouth/ear_image.py'); torch.set_num_threads(int(E('TH', 1))); torch.set_grad_enabled(False); OP = 1901858568
def brains(bs): ps = [{k: v.float() for k, v in J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt']).items()} for b in bs]; return {k: torch.cat([x[k] for x in ps]) for k in ps[0]}
if ARG[0] == 'trace':
    Z = np.load(ARG[1]); t_ = lambda k, t: torch.tensor(Z[k][t]); T, n = Z['lg'].shape[:2]; p = brains([ARG[2]]); b = types.SimpleNamespace(J=J, OP=OP, p=p, M=1, n=n, N=n, dev=torch.device('cpu'), st=J.fresh(1, n, opts=OP), belly=None); ear = Ei.Ear(b); worst, told = [0.] * 4, 0
    for t in range(T):
        look, sto, so, lamp, felt = (t_(k, t).float() for k in ('look', 'store', 'so', 'lamp', 'felt')); lg, _, _, b.st = J.beat(p, look[None], sto[None], lamp[None], so[None], felt[None], b.st, OP); b.belly = sto; ear.start = t_('pl', t).long(); lg2 = ear.hear(lg.reshape(n, 4), look, felt, so, lamp); told += int((ear.came > 0).sum())
        for j, (x, w) in enumerate(((lg2, Z['lg'][t]), (b.st[0].reshape(n, -1), Z['core'][t]), (torch.where(ear.came > 0, ear.val, 0.), Z['gk'][t] * (ear.came.numpy() > 0)), (ear.came, Z['came'][t]))): worst[j] = max(worst[j], float(np.abs(x.numpy() - w).max()))
    print(f'{T} looks, {n} lives, {told} words that called something up | largest difference from numpy: leaning {worst[0]:.1e}, core {worst[1]:.1e}, what the telling is worth {worst[2]:.1e}, how strongly it comes {worst[3]:.1e}')
else:
    import home_room as H, home_half as HH, one_child as OC; N, T, SEED = [int(x) for x in ARG[1:4]]; WAYS, BS = E('WAYS', 'learnt given seen none').split(), E('BIRTHS', '4286 4283 4284 4285').split(); p = brains(BS); M = len(BS); f2 = lambda x: ' '.join('%.2f' % float(v) for v in x); C = I.WORLDS[E('HOME_', 'ⓥ')]; C.RAW = E('RAW', '0') == '1'
    for way in WAYS:
        t0 = time.time(); w = C(M * N, torch.Generator().manual_seed(SEED), True); w.floor, w.harm = .2, 1.; me = OC.Being(J, OP, p, M, N, 'cpu', SEED); me.ear = Ei.Ear(me, raw=C.RAW, lamp=E('LAMP', 'ours'), feel=way, seed=SEED) if way != 'old' else Ei.Em.Ear(M * N, 'cpu', raw=C.RAW, lamp=E('LAMP', 'ours')); rooms = [(torch.arange(M * N), w)]; bel = torch.zeros(6, M * N); mark = None
        for t in range(T):
            me.look(rooms); bel[t * 6 // T] += I.whole(w.store).float() * 6 / T
            if t == T // 2: mark = [x.clone() for x in (w.asked, w.hit, w.asked2, w.hit2)]
        a, h, a2, h2 = [(x - y).view(M, N).sum(1).float() for x, y in zip((w.asked, w.hit, w.asked2, w.hit2), mark)]; print(f"{way:7s} | " + ' | '.join(f"{b} belly {f2(bel.view(6, M, N).mean(2)[:, j])}, first grab right {h[j] / a[j]:.2f}, told 1-10 looks before {h2[j] / a2[j]:.2f} ({int(a2[j])})" for j, b in enumerate(BS)) + (f" | worth of a telling at the end {f2((me.ear.worth.view(M, N, 81) * me.ear.over(w.look.mean(1)).view(M, N, 81)).sum(2).mean(1))}" if hasattr(me.ear, 'worth') else '') + f' | {time.time() - t0:.0f} s', flush=True)
