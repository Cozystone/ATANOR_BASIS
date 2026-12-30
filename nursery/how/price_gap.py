import sys, os; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']; os.environ['FOOD'] = '1'
import torch, gift, anyroom as Y, how_rooms as H, how_gap as GP; I, DEV = Y.I, Y.DEV; N = 2000
def hand(cls, how, seed=5):      # mindless hands, told which thing feeds ; in the time between all but 'posture' take the bites
    g = torch.Generator(device=DEV).manual_seed(seed); w = cls(N, g, False); w.floor = .2; w.harm = 1.; i = w.i; G2 = torch.Generator(device=DEV).manual_seed(6); z = lambda: torch.zeros(N, dtype=torch.long, device=DEV); belief, tried, left, last = z() - 1, z(), z(), z() - 1; order = torch.rand(N, 3, generator=G2, device=DEV).argsort(1); bel = low = 0.; NEED = torch.tensor((3, 2, 2), device=DEV)
    for t in range(64):
        w.sense(); act = lambda q: torch.where(q == 0, w.fd, torch.where(q == 1, 3, (w.fd + 1) % 3)); calm = w.wait > 0
        cur = w.way if how == 'knows' else torch.where((belief >= 0) & (tried == 0), belief, order[i, (tried - (belief >= 0).long()).clamp(min=0) % 3]); a = torch.where(w.shut, act(cur), w.fd)
        if how == 'posture': a = torch.where(calm & (last >= 0), act(last.clamp(min=0)), a)
        if how == 'lot': a = torch.randint(0, 4, (N,), generator=G2, device=DEV)
        was = w.shut.clone(); left = torch.where(was, left + 1, 0); done = was & (cur == w.way) & (left >= NEED[cur]); w.step(a); bel += float(w.store.mean()) / 64; low += float((w.store < .3).float().mean()) / 64
        if how in ('keeps', 'posture'): belief = torch.where(done, cur, belief)
        last = torch.where(done, cur, last); nxt = was & w.shut & (left >= NEED[cur]) & ~done; tried = torch.where(nxt, tried + 1, tried); left = torch.where(nxt, 0, left); tried = torch.where(~w.shut, 0, tried)
        fresh = w.shut & ~was; left = torch.where(fresh, 0, left)
    return float(w.nth.float().mean()), bel, low
for G, pace, bite, pat in ((12, .8, .2, 0), (12, 1., .2, 0), (8, .8, .2, 0), (8, 1., .2, 0), (12, .8, .1, 0), (8, .8, .1, 0), (12, .8, .2, 8), (8, 1., .2, 8), (8, .8, .1, 8), (12, .8, .1, 8), (12, .6, .1, 8), (12, .8, .2, 5), (8, .8, .1, 5)):
    cls = type('T', (GP.Gap,), dict(G=G, pace=pace, patience=pat, bite=bite)); print(f'gap 0-{G} pace {pace} bite {bite} patience {pat}: ' + ' | '.join('%s %.1f meals, belly %.2f, under .3 %.2f' % (h, *hand(cls, h)) for h in ('lot', 'round', 'posture', 'keeps', 'knows')), flush=True)
