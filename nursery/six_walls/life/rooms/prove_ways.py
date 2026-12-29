import sys, os; sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, home_room as H, home_ways as W; torch.set_grad_enabled(False); torch.set_num_threads(3)
V = H.Home.V
w = I.WORLDS['^'](4, torch.Generator().manual_seed(1), True); V = H.Home.V; m = V.mean((0, 1)); q = torch.nn.functional.normalize(V - m, dim=2); same = torch.stack([(q[i] @ q[i].T)[~torch.eye(9, dtype=bool)].mean() for i in range(3)]).mean(); oth = torch.stack([(q[i] @ q[j].T).mean() for i in range(3) for j in range(3) if i != j]).mean(); b = torch.nn.functional.normalize(torch.randn(4000, 8), dim=1); x = torch.nn.functional.normalize(b + .07 * torch.randn(4000, 8), dim=1); y = torch.nn.functional.normalize(b + .07 * torch.randn(4000, 8), dim=1); print(f'two sayings of one word at home agree {float(same):.2f}, of two words {float(oth):.2f}; in the dream {float((x * y).sum(1).mean()):.2f}')
for k in '<[]{=':
    w = I.WORLDS[k](6, torch.Generator().manual_seed(2), True); w.floor, w.harm = .2, 1.; seen = {}; W.HOMEDAY = 300
    for t in range(600):
        w.sense(); f = w.role.argmin(1).clone(); w.step((w.o == f[:, None]).float().argmax(1)); n = w.role.argmin(1)
        for i in torch.where(n != f)[0].tolist(): seen.setdefault((t >= 300), []).append(int((n[i] - f[i]) % 3))
    print(k, 'moves of food by one or two places, day one', sorted(set(seen[False])), 'day two', sorted(set(seen[True])), '| roles always one of each', bool((w.role.sort(1)[0] == torch.arange(3)).all()))
P = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); OP = 1901858568
for k in '$)^':
    n = 1500; w = I.WORLDS[k](n, torch.Generator().manual_seed(3), True) if k in I.WORLDS else None
    if w is None: continue
    w.floor, w.harm = .2, 1.; st, felt = J.fresh(1, n, opts=OP), torch.zeros(n, 17); R = [0, 0, 0, 0]; ev = lambda x: x.view(1, n, *x.shape[1:]).float()
    for t in range(64):
        w.sense(); lamp = w.lamp > 0; food = w.role.argmin(1); lk = w.look.clone(); lg, _, _, st = J.beat(P, ev(lk), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, OP); a = lg.reshape(n, 4).argmax(1); e = w.step(a)[1]; felt = J.felt_of(lk, e, a, w.savour, torch.ones(n))
        if t > 16: R[0] += int(lamp.sum()); R[1] += int((lamp & (w.met == food)).sum()); R[2] += int((~lamp).sum()); R[3] += int((~lamp & (w.met == food)).sum())
    print(f'{k}  the child as it is, newborn memory, 64 looks: called {R[0]} times, right at once {R[1] / max(1, R[0]):.2f}; on what feeds at the other looks {R[3] / R[2]:.2f}')
w = I.WORLDS['<'](4000, torch.Generator().manual_seed(5), True); w.floor, w.harm = .2, 1.; c = [0, 0]
for t in range(200):
    w.sense(); f, h = w.role.argmin(1).clone(), w.role.argmax(1).clone(); w.step((w.o == f[:, None]).float().argmax(1)); u = w.role.argmin(1) != f; c[0] += int(u.sum()); c[1] += int((u & (w.role.argmin(1) == h)).sum())
print(f"'<': of {c[0]} moves of food, {c[1] / c[0]:.3f} to what had harmed (by lot .500)")
