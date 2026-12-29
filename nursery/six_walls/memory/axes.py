"""(12-30, seat 기억) The axes along which a brain's childhood rooms push it (rows and columns of every matrix), and how hard along each: once, at birth.   python axes.py BRAIN OUT ROOMS"""
import sys, os, time; BRAIN, OUT, NO = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False); t0 = time.time()
OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; M = 16; th = E.load([BRAIN] * M); P = th.shape[1]; opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); LAY = [(k, a, b, s) for k, a, b, s in torch.load('../memory_seat/shapes.pt')['names'] if len(s) == 2 and min(s) > 1]; assert all(E.OFF[k][0] == a and E.OFF[k][1] == b for k, a, b, s in LAY)
X, a, LP, V, R, mk, _, hand, DT, FE = Y.lives(E.named(th), [(k, NO // M // 16) for k in CH], OP, 910001, act=True, floors=(.2,), T=64, rec=True)[1]; last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts); adv = E.gae(R, V, mk, .95, .95, DT); al = adv[(mk & 1) > 0]; A = [X, a, LP, ((adv - al.mean()) / al.std()).contiguous(), adv + V, FE, mk, hand, last, EL, EW]; n = a.shape[2]; cnt = torch.full((M,), 64., device=DEV); one = lambda j: E.push(th, *[z.index_select(2, torch.tensor([j], device=DEV)) for z in A], opts, cnt=cnt).nan_to_num(0, 0, 0)
F = torch.zeros(P, device=DEV); L, R_ = {k: torch.zeros(s[0], s[0], device=DEV) for k, a_, b, s in LAY}, {k: torch.zeros(s[1], s[1], device=DEV) for k, a_, b, s in LAY}
for j in range(n):
    g = one(j); F += (g * g).sum(0)
    for k, a_, b, s in LAY: w = g[:, a_:b].reshape(M, *s); L[k] += torch.bmm(w, w.transpose(1, 2)).sum(0); R_[k] += torch.bmm(w.transpose(1, 2), w).sum(0)
U = {k: (torch.linalg.eigh(L[k].double())[1].float(), torch.linalg.eigh(R_[k].double())[1].float()) for k, *_ in LAY}; FT = torch.zeros(P, device=DEV)
for j in range(n):
    g = one(j); o = g.clone()
    for k, a_, b, s in LAY: l, r = U[k]; o[:, a_:b] = (l.T @ g[:, a_:b].reshape(M, *s) @ r).reshape(M, b - a_)
    FT += (o * o).sum(0)
torch.save(dict(F=(F / n / M).cpu(), FT=(FT / n / M).cpu(), U={k: (l.cpu(), r.cpu()) for k, (l, r) in U.items()}, brain=BRAIN), OUT); print('axes of', BRAIN, 'from', n * M, 'rooms, %.0f s' % (time.time() - t0))
