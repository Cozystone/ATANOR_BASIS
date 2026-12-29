"""(12-30 05:55, seat 기억; no card) called_lean2_.py showed: the same life at home gone through with the copy's own links ends in another mind; at the look of the call itself nothing is lost.  And: how the loss leans on the links to the first order does not foretell it (it says most for the copies at home alone, who lost least).  So no more slopes: here the life is really gone through, again and again.
 A. the change of ONE group of links put into the birth brain ; the change of all groups but one: which links carry the loss
 B. the copy's links and its own memory at the call, but one part of the memory as the birth brain has it (and the other way round): which part of the memory is spoiled
 C. (after called_lean3.py) the birth brain moved in one step as far as in c1, the way a day of each kind pushes, whole or by one lesson alone
Read: chance of the called thing at the first call and at the later ones (as it is .62 .74).      python called_where.py LIVES"""
import os, sys, time, torch; N = int(sys.argv[1]); ME = 'WORK/memory_seat/'; src = open(ME + 'called_lean2_.py', encoding='utf-8').read(); sys.argv = ['called_lean2_.py', '../nursery/night/calm/c1', '8', str(N)]; exec(src[src.index('import os, sys'):src.index('@torch.no_grad()\ndef only_the_look')]); torch.set_grad_enabled(False)
say = lambda r: ' '.join('%.2f/%.2f' % (float(x[0, 0]), float(x[1:, 0].mean())) for x in r); G = {}
for k, (a, b, z) in OFF.items(): G.setdefault(k.split('.')[0], []).append((a, b))
take = [0, 1, 2, 3, 5, 10]; print('copies of c1 (first call/later): birth', say(through(th0)), '|', say(through(th0 + D[take])), f'| {time.time() - t0:.0f} s', flush=True)
for i in take:
    only, but = torch.zeros(len(G), D.shape[1]), D[i].repeat(len(G), 1)
    for j, r in enumerate(G.values()):
        for a, b in r: only[j, a:b] = D[i, a:b]; but[j, a:b] = 0
    ro, rb = through(th0 + only), through(th0 + but); order = ro[:, 1:, 0].mean(1).argsort(); ks = list(G)
    print(f'A copy {i + 1} {arms[i]}: its whole change {say(through(th0 + D[i:i + 1]))} ; one group alone, worst first: ' + ', '.join(f'{ks[j]} {say(ro[j:j + 1])}' for j in order[:6]) + ' ; all but one group, best first: ' + ', '.join(f'{ks[j]} {say(rb[j:j + 1])}' for j in rb[:, 1:, 0].mean(1).argsort(descending=True)[:6]) + f' | {time.time() - t0:.0f} s', flush=True)
NAMES = ['core h', 'quick sheets S S2', 'last scene', 'led', 'sixteen sheets', 'belief', 'scene', 'lead']
def minds(th):      # the memory each brain has at every call of the one life
    p = named(th); m = len(th); st = start(m); out = []
    for t in range(len(X)):
        if t >= WARM and (t - WARM) % 10 == 0: out.append(st)
        *_, st = step(p, X[t][None].expand(m, -1, -1), st)
    return out
own, old = minds(th0 + D[take]), minds(th0); m = len(take)
def at_call(th, sts): p = named(th); return torch.stack([step(p, X[WARM + 10 * c][None].expand(m, -1, -1), sts[c])[0].reshape(m, N, 4).softmax(2).gather(2, To[c][None, :, None].expand(m, N, 1))[..., 0].mean(1) for c in range(CALLS)], 1)
q = lambda r: ' '.join('%.2f/%.2f' % (float(x[0]), float(x[1:].mean())) for x in r); wide = lambda st: tuple(x.expand(m, *x.shape[1:]) for x in st)
print('B columns: copies', [i + 1 for i in take]); print('  its links, its memory        ', q(at_call(th0 + D[take], own))); print('  its links, birth memory      ', q(at_call(th0 + D[take], [wide(s) for s in old]))); print('  birth links, its memory      ', q(at_call(th0.expand(m, -1), own)))
for j in range(len(old[0])): print(f'  its links, its memory but {NAMES[j]:18s} of birth {q(at_call(th0 + D[take], [tuple(o if i == j else s for i, (s, o) in enumerate(zip(a, wide(b)))) for a, b in zip(own, old)]))} | birth links and memory but {NAMES[j]:18s} its own {q(at_call(th0.expand(m, -1), [tuple(s if i == j else o for i, (s, o) in enumerate(zip(a, wide(b)))) for a, b in zip(own, old)]))}', flush=True)
if os.path.exists(ME + 'kt/called_lean3.pt'):
    res = torch.load(ME + 'kt/called_lean3.pt', map_location='cpu', weights_only=False); way = D.norm(dim=1); idx = lambda f: [i for i, a in enumerate(arms) if f(a)]; far = {'home': way[idx(lambda a: a.startswith('^/0'))].mean(), 'mixed': way[idx(lambda a: a.startswith('^/.25'))].mean(), 'new': way[idx(lambda a: a.startswith('kprw') and 'turn' in a)].mean()}; print('C the way of a day in one step (as far as in c1): all three lessons, surprise alone, worth alone, feeling alone, all but feeling')
    for (kind, cold), (S_, go, raw) in res.items(): w = far[kind] / sum(go).norm(); print(f'  {kind:6s} {"from an empty memory  " if cold else "from the memory of then"} {say(through(th0 - w * torch.stack([sum(go), go[0], go[1], go[2], go[0] + go[1]])))} | half as far {say(through(th0 - .5 * w * torch.stack([sum(go), go[0], go[1], go[2], go[0] + go[1]])))} | {time.time() - t0:.0f} s', flush=True)
