"""NET=corr and NET=unit in the seconds nursery (sflock.py). CPU, no rearing.     python sflock_corr_check.py"""
import os; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import importlib.util, time, torch; torch.set_num_threads(3)
import flock as F, sflock as S, infant2 as I
sp = importlib.util.spec_from_file_location('old_sflock', 'trial/done/sflock_before_corr.py'); O = importlib.util.module_from_spec(sp); sp.loader.exec_module(O)
t0 = time.time(); bad = []; assert I.DEV == 'cpu' or str(I.DEV) == 'cpu'
def say(name, x, ok): print(f"{'ok  ' if ok else 'FAIL'} {name}: {x}", flush=True); bad.extend([] if ok else [name])
def weights(net, M, noise=.05, mul=1.): return {k: (v[None].repeat(M, *[1] * v.dim()) + noise * torch.randn(M, *v.shape)) * mul for k, v in F.make(net, 3).state_dict().items() if k != 'eye'}
def seen(M, T, n): return torch.randn(M, T, n, I.K, I.D), torch.rand(M, T, n, 2), torch.randn(M, T, n, I.D + 2 * I.A + 1), torch.randn(M, T, n, I.W)
gaps = lambda *z: torch.exp(torch.rand(*z) * 2.0794 - 1.3863)      # as live(): 1/4 to 2 s
diff = lambda a, b: max(float((x - y).abs().max()) for x, y in zip(a, b))
def steps(net, p, ob, d, h):
    o = []
    for t in range(d.shape[1]): h, *r = S.fwd(net, p, *(x[:, t:t + 1] for x in ob), h, d[:, t:t + 1]); o.append(r)
    return [h] + [torch.cat(x, 1) for x in zip(*o)]
torch.manual_seed(0); M, T, n = 2, 80, 16
for net in ('corr', 'unit'):
    H = F.HID[net]; C = H - 24 * 12
    for tag, mul in (('newborn', 1.), ('weights x3', 3.)):
        with torch.no_grad():
            p = weights(net, M, mul=mul); ob = seen(M, T, n); h = torch.randn(M, n, H) * .3; one = torch.ones(M, T, n); d = gaps(M, T, n)
            a, b = F.fwd(net, p, *ob, h), S.fwd(net, p, *ob, h, one); x = diff(a, b); say(f'1 {net} {tag}: one a second = the beats nursery', f'{x:.1e} (largest value {max(float(v.abs().max()) for v in a):.1f})', x < 2e-4)
            w = S.fwd(net, p, *ob, h, d); x = diff(w, steps(net, p, ob, d, h)); say(f'2 {net} {tag}: step by step = whole, uneven', f'{x:.1e}', x < 2e-4)
            say(f'  {net} {tag}: uneven time does change the answer', f'{diff(w, b):.1e}', diff(w, b) > 1e-3)
    p = {k: v.requires_grad_() for k, v in weights(net, M).items()}; ob = seen(M, T, n); c, lg, v, fo = S.fwd(net, p, *ob, torch.zeros(M, n, H), gaps(M, T, n))
    G = torch.autograd.grad(lg.log_softmax(3)[..., 0].mean() + (v ** 2).mean() + (fo ** 2).mean() + (c ** 2).mean(), list(p.values())); fin = all(bool(torch.isfinite(g).all()) for g in G); small = min((float(g.abs().max()), k) for g, k in zip(G, p)); say(f'4 {net} gradients over {T} looks', f'finite {fin}, largest {max(float(g.abs().max()) for g in G):.1e}, smallest of the weights\' largest {small[0]:.1e} ({small[1]})', fin and small[0] > 0)
with torch.no_grad():
    for net in ('gru', 'hebb'):
        p = weights(net, M); ob = seen(M, T, n); d = gaps(M, T, n); h = torch.randn(M, n, F.HID[net]) * .3; x = diff(S.fwd(net, p, *ob, h, d), O.fwd(net, p, *ob, h, d)); q = [z[:, :1] for z in ob]; y = diff(S.fwd(net, p, *q, h, d[:, :1]), O.fwd(net, p, *q, h, d[:, :1])); say(f'3 {net} same as the old sflock', f'whole {x:.1e}, one look {y:.1e}', x == 0 and y == 0)
    # 5: the sheet over long lives. unit: a step of a in (0,1] along a unit pre gives |S'| <= keep |S (1 - a pp')| + a |post| in every row
    T = 400
    for net in ('unit', 'corr'):
        for tag, mul, wide, pull in (('newborn', 1., False, 0.), ('weights x3', 3., False, 0.), ('gate and keep wide open, lasting inputs', 3., True, 0.), ('the same, all gaps 2 s', 3., True, 2.)):
            p = weights(net, M, mul=mul); ob = seen(M, T, n)
            if wide: p['gate.bias'] = p['gate.bias'] * 0 + 30.; ob = [x[:, :1].expand_as(x) for x in ob]
            d = gaps(M, T, n) if not pull else torch.full((M, T, n), pull); h = torch.zeros(M, n, F.HID[net]); top = []; C = F.HID[net] - 24 * 12
            for t in range(T): h = S.fwd(net, p, *(x[:, t:t + 1] for x in ob), h, d[:, t:t + 1])[0]; top.append(float(h[..., C:].view(M, n, 12, 24).norm(dim=3).max()))
            top = torch.tensor(top); m, l = float(top.max()), float(top[-50:].max()); txt = f'largest row length {m:.3g}, in the last 50 looks {l:.3g}'
            if net == 'unit': say(f'5 unit sheet over {T} looks, {tag}', txt, bool(torch.isfinite(top).all()) and m < 24)
            else: print(f'note corr sheet over {T} looks, {tag}: {txt}', flush=True)
print(f"{'ALL HELD' if not bad else 'DID NOT HOLD: ' + '; '.join(bad)}   {time.time() - t0:.0f} s")
