# hands without a mind in the house where a parent tries this and that, on the processor.  The first cover she meets alone (cover 3), one count a life ; and all her own covers
import os, sys; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.stdout.reconfigure(encoding='utf-8')
import torch, infant2 as I, how_shown; from infant2 import DEV, K
def run(kind, hand, n=int(os.environ.get("N", 3000)), seed=int(os.environ.get("SEED", 5)), T=64):
    g = torch.Generator(device=DEV).manual_seed(seed); w = I.WORLDS[kind](n, g, False); i = torch.arange(n); m = dict(note=torch.full((n,), -1), did=torch.zeros(n, 3), under=torch.zeros(n, 3), last=torch.ones(n, dtype=torch.long), lastu=torch.zeros(n, dtype=torch.long), won=torch.zeros(n, dtype=torch.bool))
    was = torch.zeros(n, dtype=torch.bool); gap = torch.zeros(n, dtype=torch.long); R = {b: [0, 0] for b in (1, 3, 8, 16, 32)}; A = [0, 0]; led_opened = [0, 0]; own = torch.zeros(n)
    for t in range(T):
        w.sense(); shut = w.shut.clone(); start = shut & ~was & w.alive; r = torch.rand(n, 3, generator=torch.Generator().manual_seed(1000 + t)); c = hand(m, r); a = torch.where(c == 0, w.fd, torch.where(c == 1, torch.full((n,), K), (w.fd + 1) % 3)); a = torch.where(shut, a, w.fd)
        led = w.lead_on & shut; a = w.guide(a); kind_ = torch.where(a == w.fd, 0, torch.where(a == K, 1, 2)); mine = start & (w.cov % 2 == 1) & (w.cov > 1); assert not (mine & led).any(); own += mine.float(); A[0] += int((kind_ == w.way)[mine].sum()); A[1] += int(mine.sum())
        for b in R: x = mine & (w.cov == 3) & (gap == b); R[b][0] += int((kind_ == w.way)[x].sum()); R[b][1] += int(x.sum())
        cov = w.cov.clone(); way = w.way.clone(); m['did'][i, kind_] += w.alive.float(); m['under'][i, kind_] += (shut & w.alive).float(); m['last'] = kind_; m['lastu'] = torch.where(shut, kind_, m['lastu']); w.step(a); op = w.opened[-1]; m['note'] = torch.where(op, way, m['note']); m['won'] = torch.where(shut, op, m['won'])
        gone = shut & ~w.shut; ate = (w.wait > 0); gap = torch.where(ate & (w.wait > gap - 0) & (w.wait >= 1) & ~(prev > 0 if t else torch.zeros_like(ate)), w.wait, gap); prev = w.wait.clone(); was = w.shut & (w.since > 0)
    return ' '.join('%d: %.2f (%d)' % (b, x / max(1, y), y) for b, (x, y) in R.items()), 'all her own covers %.2f, %.1f a visit' % (A[0] / max(1, A[1]), float(own.mean())), 'alive %.2f' % float(w.alive.float().mean())
two = lambda l, r: (l + 1 + (r[:, 0] > .5).long()) % 3
H = {'a note of what opened': lambda m, r: torch.where(m['note'] < 0, r.argmax(1), m['note']), 'last act under a cover': lambda m, r: m['lastu'], 'same if it opened, else another': lambda m, r: torch.where(m['won'], m['lastu'], two(m['lastu'], r)), 'most done under covers': lambda m, r: (m['under'] + r * .01).argmax(1), 'most done at all': lambda m, r: (m['did'] + r * .01).argmax(1), 'last act of all': lambda m, r: m['last'], 'by lot': lambda m, r: r.argmax(1), 'always push': lambda m, r: torch.zeros_like(m['last'])}
for k in sys.argv[1] if len(sys.argv) > 1 else '㋝㋞㋟':
    for h, f in H.items(): print(k, h.ljust(30), *run(k, f), sep=' | ', flush=True)
