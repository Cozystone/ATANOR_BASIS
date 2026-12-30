# hands without a mind in the shown house, on the processor
import os, sys; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.stdout.reconfigure(encoding='utf-8')
import torch, infant2 as I, how_shown; from infant2 import DEV, K
def run(kind, hand, n=3000, seed=5, T=64):
    g = torch.Generator(device=DEV).manual_seed(seed); w = I.WORLDS[kind](n, g, False); i = torch.arange(n); note = torch.full((n,), -1); cnt = torch.zeros(n, 3); lastk = torch.full((n,), 1); right = torch.zeros(9); tot = torch.zeros(9); opened1 = torch.full((n,), 99); shown = torch.zeros(n, 3); first_of = {}
    fresh = torch.ones(n, dtype=torch.bool); gapb = torch.zeros(n, dtype=torch.long); R = {b: [0, 0] for b in (0, 3, 8, 16, 32)}; covers = torch.zeros(n)
    was = torch.zeros(n, dtype=torch.bool); wmax = torch.zeros(n, dtype=torch.long)
    for t in range(T):
        w.sense(); shut = w.shut.clone(); start = shut & ~was & w.alive; covers += start.float(); act = {0: w.fd, 1: torch.full((n,), K), 2: (w.fd + 1) % 3}
        c = hand(note, cnt, lastk, torch.rand(n, 3, generator=torch.Generator().manual_seed(1000 + t))); a = torch.where(c == 0, w.fd, torch.where(c == 1, torch.full((n,), K), (w.fd + 1) % 3)); a = torch.where(shut, a, w.fd)
        nth = w.nth.clone(); led = w.lead_on & shut; a = w.guide(a); kind_ = torch.where(a == w.fd, 0, torch.where(a == K, 1, 2)); own = start & (nth == 1)      # the first cover she meets alone: every life counts once
        for b in R: m = own & (wmax == b); R[b][0] += int((kind_ == w.way)[m].sum()); R[b][1] += int(m.sum())
        way = w.way.clone(); nth0 = w.nth.clone(); shown[i, kind_] += led.float(); cnt[i, kind_] += 1; lastk = kind_; was = shut & w.alive
        w.step(a); op = w.opened[-1]; note = torch.where(op, way, note); done = w.nth > nth0; opened1 = torch.where(done & (nth0 == 0), torch.full_like(opened1, t + 1), opened1); wmax = torch.where(done, w.wait, wmax); was = was & ~done
    return ' '.join('%d: %.2f (%d)' % (b, x / max(1, y), y) for b, (x, y) in R.items()), 'covers a visit %.1f' % float(covers.mean()), 'first meal at look %.1f, never %.3f' % (float(opened1[opened1 < 99].float().mean()), float((opened1 == 99).float().mean())), 'acts shown push/rest/other ' + ' '.join('%.2f' % float(x) for x in shown.mean(0)), 'alive %.2f' % float(w.alive.float().mean())
H = {'a note of what opened last': lambda n, c, l, r: torch.where(n < 0, r.argmax(1), n), 'what the hand did most': lambda n, c, l, r: (c + r * .01).argmax(1), 'what it did last': lambda n, c, l, r: l, 'by lot': lambda n, c, l, r: r.argmax(1), 'always push': lambda n, c, l, r: torch.zeros_like(l)}
for k in '㋝㋞':
    for h, f in H.items(): print(k, h.ljust(28), *run(k, f), sep=' | ', flush=True)
