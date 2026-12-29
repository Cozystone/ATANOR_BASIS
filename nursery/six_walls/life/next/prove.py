"""proves home_room.py and home_grows.py lying beside this file: (1) the ear, (2) a home made anew at every visit is the same home, for every law, (3) the law may change from day to day and what was known still holds, (4) prices, (5) the child as it is"""
import sys, os; HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'body']; sys.path.insert(0, HERE); sys.argv = ['x', '-']
import torch, time, home_room as H, home_grows as G, plain_5 as J, infant2 as I; torch.set_num_threads(3); assert os.path.dirname(H.__file__) == HERE; W = I.WORLDS; t0 = time.time()
def run(kinds, cut, n=6, T=960, share=False):
    H.Home.LAST.clear(); g = torch.Generator().manual_seed(5); who = torch.tensor([3, 1, 4, 0, 9, 7]); L, w, al, store = [], None, torch.Generator().manual_seed(6), torch.ones(n)
    for t in range(T):
        k = kinds[t * len(kinds) // T]
        if w is None or (cut and t % 64 == 0) or k != kinds[(t - 1) * len(kinds) // T]: s_ = g.get_state(); w = W[k](n, g, False); (t > 0) and g.set_state(s_); w.floor, w.harm = .2, 1.; w.came(who); w.store = store.clone()
        w.sense(); a = torch.randint(0, 4, (n,), generator=al); L.append(torch.cat([w.look.flatten(1), w.sound, w.lamp[:, None], w.store[:, None], w.quiet[:, None].float(), w.asked[:, None].float()], 1).clone()); w.step(a); store = w.store
    return torch.stack(L), w
G.New.DAY = 200
for k in '^=!#%': a, b = run(k, False)[0], run(k, True)[0]; print(f"2 '{k}' uncut against made anew at every visit: largest difference {float((a - b).abs().max()):.1e}")
_, w0 = run('=', True); k0, r0 = w0.k.clone(), w0.role.clone(); w1 = W['#'](6, torch.Generator().manual_seed(9), False); w1.came(torch.tensor([3, 1, 4, 0, 9, 7])); nx = w1.nxt; kept = sum(int(nx[i, j] == (j - k0[i]) % 3) for i in range(6) for j in range(3)); go = lambda i, j, m: j if m == 0 else go(i, int(nx[i, j]), m - 1); ring = all(len({go(i, 0, m) for m in range(4)}) == 4 for i in range(6)); print(f"3 the second room opens: steps of the old order that still hold {kept} of 18 (12 expected), a full round of four in every home {ring}, food where it was {bool((w1.f == r0.argmin(1)).all())}")
lk = G.Grown.LOOK; s_ = (lk @ lk.T).fill_diagonal_(-1); print('   the twelve looks: most alike pair %.2f; red blue yellow among themselves %.2f' % (float(s_.max()), float(s_[:3, :3].max())))
def play(k, mind, n=1500, T=1800):
    w = W[k](n, torch.Generator().manual_seed(2), True); w.floor, w.harm = .2, 1.; N_ = 5; tried = torch.zeros(n, N_, dtype=torch.bool); last = torch.full((n,), -1); fed = torch.zeros(n, dtype=torch.bool); g = torch.Generator().manual_seed(3); b = 0.; i = torch.arange(n)
    for t in range(T):
        w.sense(); here = torch.zeros(n, N_, dtype=torch.bool).scatter(1, w.o, True); food = w.role.argmin(1) if k != '#' else w.f
        if mind == 'law': aim = torch.where(here[i, food], food, 4)
        else:
            tried[i[fed]] = False; m = (~fed) & (last >= 0) & (last < 4); tried[i[m], last[m]] = True; free = here & ~tried; free[:, 4] = False; c = (torch.rand(n, N_, generator=g) * free).argmax(1); none = ~free.any(1); door = here[:, 4]; c = torch.where(none & door, 4, c); stuck = none & ~door; tried[i[stuck]] = False; c = torch.where(stuck, w.o[:, 0], c); full = tried[:, :4].all(1); tried[i[full]] = False; aim = torch.where(fed, last, c)
        e = w.step((w.o == aim[:, None]).float().argmax(1))[1]; last = w.o_was[i, e.clamp(max=2)] if hasattr(w, 'o_was') else w.o[i, e.clamp(max=2)]; fed = last == food; b += float(I.whole(w.store).mean())
    q = f", first time after the word {float(w.hit1.sum() / w.asked1.sum()):.3f}" if k == '%' else ''; print(f"4 '{k}' {'who knows the law ' if mind == 'law' else 'who knows nothing '} belly {b / T:.3f}, first other thing right {float(w.hit.sum() / w.asked.sum()):.3f}{q}")
for k in '=!#%': [play(k, m) for m in ('law', 'nothing')]
Z = torch.load('WORK/maker/life_now.pt', map_location='cpu', weights_only=False); P = J.load([Z['brain']]); n = 24; ev = lambda x: x.view(1, n, *x.shape[1:]).float(); G.New.DAY = 1800
with torch.no_grad():
    for k in '=!#%':
        w = W[k](n, torch.Generator().manual_seed(11), True); w.floor, w.harm = .2, 1.; st = tuple(x.repeat(1, n, *[1] * (x.dim() - 2)) for x in Z['st']); felt = Z['felt'].repeat(n, 1); b = 0.; mid = None; T = 5400
        for t in range(T):
            w.sense(); st = H.napped(st, w.nap[None]); look = w.look.clone(); lg, _, _, st = J.beat(P, ev(look), ev(w.store), ev(w.lamp), ev(w.sound), ev(felt), st, 1901858568); a = lg.reshape(n, 4).argmax(1); e = w.step(a)[1]; felt = J.felt_of(look, e, a, w.savour, torch.ones(n)); b += float(I.whole(w.store).mean()); mid = (w.asked.clone(), w.hit.clone()) if t == T // 2 else mid
        p = (w.hit - mid[1]) / (w.asked - mid[0]).clamp(min=1); q = f", first time after the word {float(w.hit1.sum() / w.asked1.sum()):.3f} of {int(w.asked1.sum())}" if k == '%' else ''; print(f"5 '{k}' the child as it is, an hour and a half, {n} copies: belly {b / T:.3f}, first other thing right in the second half {float(p.mean()):.3f} (standard error {float(p.std() / n ** .5):.3f}){q} | {time.time() - t0:.0f} s", flush=True)
