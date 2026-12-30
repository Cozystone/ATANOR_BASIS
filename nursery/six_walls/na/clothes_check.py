"""Is it the same visit in other clothes? (12-30 09:20, seat na)   CPU=1 .. python ../na_check/clothes_check.py KINDS VISITS SEED BRAIN[:copy] ..   (from nursery)
   1 the record hangs together: what is felt is the thing that lay where the hand came to, in its new clothes ; what was done is what is said to have been done
   2 the rule is there still: how many visits can be told by one rule (r: one of the sixteen signed numbers says what is good ; stairs: a thing that was good is never bad when the same three clues come again)
   3 she reads it as well: how likely the good thing is to her at looks 33-64 when she goes through the visit again, in its own clothes and in the new ones ; and in clothes that are WRONG (the places changed for the eye only)
   4 what the lead asked: how much of what was done would she still do (the mean of min(1, now / then)), own clothes and new"""
import sys, os, math, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', 'night/live', '../na_check']; sys.argv = ['x', '-']; os.environ['FOOD'] = '1'; import torch, own_cpu, two_counts as T2; own_cpu.mend(T2); torch.set_num_threads(int(os.environ.get('TH', 6))); [__import__(x) for x in os.environ.get('ROOMFILES', '').split(',') if x]; import clothes as C
I, J, DEV, A, OP = T2.I, T2.J, T2.DEV, T2.A, T2.OP; KINDS, N, SEED, FILES = ARG[0], int(ARG[1]), int(ARG[2]), ARG[3:]; t0 = time.time(); IDEN = 0 | 1 << 2 | 2 << 4 | 3 << 6; g2 = torch.Generator(device=DEV).manual_seed(SEED + 5)
def live(p, k):
    g = torch.Generator(device=DEV).manual_seed(SEED + ord(k)); w = I.WORLDS[k](N, g, False); w.floor, w.harm, w.room, w.wide = .2, 1., k, N; st = J.fresh(1, N, opts=OP); felt = torch.zeros(N, 17, device=DEV); i = torch.arange(N, device=DEV); Z = [[] for _ in range(8)]
    for t in range(64):
        w.sense(); look, store, al, lamp, snd = w.look.float(), w.store.float(), w.alive.float(), w.lamp.float(), w.sound.float(); X = torch.cat([look.flatten(1), snd, store[:, None], lamp[:, None], felt], 1); V = lambda x: x[None].float(); lg, v, _, st = J.beat(p, V(look), V(store), V(lamp), V(snd), V(felt), st, OP); lp = lg.reshape(N, A).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=g)[:, 0]; best = w.best.clone(); W = w.wire.clone() if torch.is_tensor(getattr(w, 'wire', None)) else torch.arange(A, device=DEV).expand(N, A); cue = w.cue.clone() if hasattr(w, 'cue') else torch.zeros(N, 3, 6, dtype=torch.long, device=DEV); r, e, _, pr, _ = w.step(a)
        for z, x in zip(Z, (X, a.to(torch.uint8), lp[i, a], best, W, al, e, J.trusted(st).float()[0])): z.append(x)
        felt = J.felt_of(look, e, a, w.savour.float(), al)
    X, a, LP, best, W, al, e, FT = (torch.stack(z)[None].contiguous() for z in Z); last = torch.zeros(1, 64, N, 24, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; return (X, a, LP, LP * 0, LP * 0, X[..., 50] * 0, al.to(torch.uint8), torch.full_like(a, IDEN), last, None, None, FT), best, W, e, w
def again(p, X):      # her own way through these looks, nothing told
    st = J.fresh(1, N, opts=OP); lp, ft = [], []
    for t in range(64): x = X[:, t]; lg, _, _, st = J.beat(p, x[..., :24].reshape(1, N, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); lp.append(lg.reshape(N, A).log_softmax(1)); ft.append(J.trusted(st).float()[0])
    return torch.stack(lp), torch.stack(ft)      # looks visits acts
def hangs(Z, e2):      # e2: where the hand came to, in the new seats
    X, a = Z[0], Z[1]; look = X[..., :24].reshape(1, 64, N, 3, 8); z = torch.cat([look, torch.zeros_like(look[:, :, :, :1])], 3); on = (Z[6][:, :-1] > 0).float(); thing = z.gather(3, e2[..., None, None].expand(1, 64, N, 1, 8))[:, :, :, 0]; f = X[:, 1:, :, 34:51]
    return float(((f[..., :8] - thing[:, :-1]).abs().amax(3) * on).max()), float(((f[..., 8:12].argmax(3) != e2[:, :-1]) * on).sum()), float(((f[..., 12:16].argmax(3) != a[:, :-1].long()) * on).sum())
def one_rule(k, Z, cue):
    X, on = Z[0], Z[6][:, :-1] > 0; f = X[0, 1:, :, 34:51]; touched = on[0] & (f[..., 11] < .5); good = f[..., 16] > 0; look = X[0, :-1, :, :24].reshape(63, N, 3, 8)
    if k in 'rwz': s = torch.cat([look, -look], 3); top = s == s.amax(2, keepdim=True); e = f[..., 8:12].argmax(2).clamp(max=2); hit = top.gather(2, e[..., None, None].expand(63, N, 1, 16))[:, :, 0]; return float(((hit == good[..., None]) | ~touched[..., None]).all(0).any(1).float().mean())
    key = torch.cat([(f[..., :8] * 100).round(), (X[0, :-1, :, 24:32] * 100).round(), f[..., 8:12] * 7, X[0, :-1, :, 33:34]], 2); bad = 0      # the thing as it looks, the sound, the place, the lamp
    for v in range(min(N, 60)):
        seen = {}
        for t in range(63):
            if touched[t, v]:
                q = tuple(key[t, v].tolist()); bad += seen.setdefault(q, bool(good[t, v])) != bool(good[t, v])
    return bad
for x in FILES:
    x, *c = x.split(':'); z = torch.load(x, map_location='cpu', weights_only=False); z = T2.flat(z) if isinstance(z, list) else T2.E.load([x]); z = z[[int(c[0])]] if c else z[:1]; z[:, T2.E.OFF['bank.trust'][0]] = math.log(.3); p = T2.E.named(z); print('brain', x.split('/')[-2:], c, flush=True)
    for k in KINDS:
        Z, best, W, e, w = live(p, k); Z2 = C.dress(Z, g2, kind=k); to = C.LAST['to'].clone(); e2 = to[None, None].expand(1, 64, N, 4).gather(3, e[..., None])[..., 0]; al = Z[6][0] > 0; ask = al & (best[0] < 3) & (torch.arange(64, device=DEV)[:, None] >= 32)
        def read(X, back):      # back: visits x acts, where each of the old acts went
            lp, ft = again(p, X); lp = lp.gather(2, back[None].expand(64, N, 4)); good = (lp.exp() * (W[0] == best[0][..., None])).sum(2); now = lp.gather(2, Z[1][0].long()[..., None])[..., 0]; rho = (now - Z[2][0]).exp().clamp(max=1); m = lambda x, o: float((x * o).sum() / o.sum()); q = [al & (torch.arange(64, device=DEV)[:, None] >= u) & (torch.arange(64, device=DEV)[:, None] < v) for u, v in ((0, 8), (8, 32), (32, 64))]; return m(good, ask), m(rho, al), [m(rho, o) for o in q], float(((now - Z[2][0]).abs() * al).max()), float((ft - Z[11][0]).abs().sum(2)[al].mean())
        same = torch.arange(4, device=DEV).expand(N, 4); wrong = Z[0].clone(); q = torch.rand(N, 3, generator=g2, device=DEV).argsort(1); wrong[..., :24] = wrong[..., :24].reshape(1, 64, N, 3, 8).gather(3, q[None, None, :, :, None].expand(1, 64, N, 3, 8)).flatten(3)
        own, new, bad = read(Z[0], same), read(Z2[0], to), read(wrong, same); f = lambda y: f'{y[0]:.3f} | still done {y[1]:.2f} (looks 1-8 {y[2][0]:.2f}, 9-32 {y[2][1]:.2f}, 33-64 {y[2][2]:.2f})'
        print(f'{k} hangs together, own {hangs(Z, e)} new {hangs(Z2, e2)} | told by one rule, own {one_rule(k, Z, None)} new {one_rule(k, Z2, None)} | hand code {sorted(set(Z2[7].flatten().tolist()))}\n   the good thing at looks 33-64: own clothes {f(own)}  [largest gap to the day {own[3]:.4f}]\n                                  new clothes {f(new)}  voices heard otherwise by {new[4]:.3f} of 1\n                                  WRONG       {f(bad)}   ({time.time() - t0:.0f} s)', flush=True)
print('END')
