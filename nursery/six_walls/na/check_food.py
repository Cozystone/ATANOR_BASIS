"""Does the switch do what it says?  (seat na, 12-30)      from nursery:  python ../na_check/check_food.py BRAIN BRAIN       with CPU=1: only the walking side
1 off = the old code, number for number    2 on = the first form it was found in (foodmind.py)    3 on the card: what the push reckons = the true slope of the walking side, off and on"""
import sys, os, math, types; FILES = sys.argv[1:3]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']; CPU = bool(os.environ.get('CPU'))
import importlib.util, torch; from pathlib import Path
s = importlib.util.spec_from_file_location('old_plain', Path('fast9/plain_5.py').resolve()); OLD = importlib.util.module_from_spec(s); s.loader.exec_module(OLD)
import gift; import plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I; DEV = I.DEV; torch.set_num_threads(4); OFF, ON, T, n, M = 1901858568, gift.OP, 64, 24, 2
if not CPU: torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
class Seen:      # walks one record of looks through a brain
    @staticmethod
    def go(beat, fresh, p, X, op): st = fresh(M, X.shape[2], opts=op); out = []; [out.append((o := beat(p, X[:, t, :, :24].reshape(M, -1, 3, 8), X[:, t, :, 32], X[:, t, :, 33], X[:, t, :, 24:32], X[:, t, :, 34:], out[-1][3] if out else st, op))) for t in range(X.shape[1])]; return torch.stack([o[0] for o in out]), torch.stack([o[1] for o in out]), torch.stack([o[2] for o in out]), out[-1][3]
p = J.load(FILES)
with torch.no_grad():
    for room in 'ⒶG': _, Z = Y.lives(p, [(room, n)], OFF, 5, act=True, floors=(0., .2), rec=True); X = Z[0]; a, b = Seen.go(OLD.beat, OLD.fresh, p, X, OFF), Seen.go(J.beat, J.fresh, p, X, OFF); print('1 off, room', room, 'largest difference from the old code', max(float((x - y).abs().max()) for x, y in zip(a[:3], b[:3])), '| state', max(float((x - y).abs().max()) for x, y in zip(a[3], b[3])))
    q = {**p, 'bank.trust': p['bank.trust'].clone()}; q['bank.trust'][:, 0] = math.log(.3)
    import foodmind; q2 = {**q, 'food': torch.stack([q['bank.trust'][:, 0], torch.zeros(M, device=DEV)], 1)}; a, b = Seen.go(foodmind.J.beat, foodmind.J.fresh, q2, X, OFF), Seen.go(J.beat, J.fresh, q, X, ON); print('2 on, largest difference from the form it was found in', max(float((x - y).abs().max()) for x, y in zip(a[:3], b[:3])))
    st = OLD.fresh(M, n, opts=OFF); x = X[:, 0]; o = J.beat(q, x[..., :24].reshape(M, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, ON); print('  a life begun without the gift goes on with it: state', tuple(st[5].shape), '->', tuple(o[3][5].shape))
if not CPU:
    import engine as E; th = E.load(FILES); g = torch.Generator(device=DEV).manual_seed(4); n = 12
    for op, nm in ((OFF, 'off'), (ON, 'on')):
        th_ = th.clone(); th_[:, E.OFF['bank.trust'][0]] = math.log(.3) if op < 0 else th[:, E.OFF['bank.trust'][0]]; opts = torch.full((M,), op, dtype=torch.int32, device=DEV)
        with torch.no_grad(): _, Z = Y.lives(E.named(th_), [('Ⓐ', n)], op, 6, act=True, floors=(0., .2), rec=True)
        X, a, LP, V, R, mk, _, hand, DT, FE, *FT = Z; adv, ret, lp0 = torch.randn(M, T, n, generator=g, device=DEV), V + .3 * torch.randn(M, T, n, generator=g, device=DEV), LP + .1 * torch.randn(M, T, n, generator=g, device=DEV); EL, EW = E.gone(DT, opts)
        with torch.no_grad(): mine = E.named(E.push(th_, X, a, lp0, adv, ret, FE, mk, hand, torch.zeros(M, T, n, 24, device=DEV), EL, EW, opts, FT=FT[0] if FT else None))
        for m in range(M):
            ps = {k: v[m:m + 1].double().detach().requires_grad_() for k, v in E.named(th_).items()}; st = J.fresh(1, n, torch.double, opts=op); Xd = X[m:m + 1].double(); al = (mk[m] & 1).double(); lp, v, fo = [], [], []; i = torch.arange(n)
            for t in range(T): x = Xd[:, t]; o = J.beat(ps, x[..., :24].view(1, n, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:], st, op); st = o[3]; aa = a[m, t].long(); lp.append(o[0].log_softmax(2)[0, i, aa]); v.append(o[1][0]); fo.append(o[2][0, i, aa])
            lp, v, fo = torch.stack(lp), torch.stack(v), torch.stack(fo); f = lambda x: (x * al).sum() / al.sum(); k = (lp - lp0[m]).exp(); loss = -f(torch.min(k * adv[m], k.clamp(.8, 1.2) * adv[m])) + .5 * f((v - ret[m]) ** 2) + f((fo - FE[m].double() * 10) ** 2); G = dict(zip(ps, torch.autograd.grad(loss, list(ps.values()), allow_unused=True)))
            er = {k: float((mine[k][m] - G[k][0]).norm() / G[k][0].norm().clamp(min=1e-9)) for k in G if G[k] is not None and float(G[k].abs().max()) > 1e-9}; w = max(er.items(), key=lambda x: x[1]); print('3', nm, 'birth', m, '| walking on the card against double numbers %.0e' % float(((lp - LP[m]) * al).abs().max()), '| push against the true slope: worst wire', w[0], '%.0e' % w[1], '| the trust %.0e' % er['bank.trust'])
