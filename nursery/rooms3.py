"""T: when. One of three things feeds, and after a meal it needs its own time to ripen again (the time differs from life to life). Touching it too soon, or touching the others, hurts a little. Nothing in view tells ripe from unripe.
right is asked at two moments only, the beat before it ripens (rest) and the beat it is ripe (touch): always resting or never knowing when = .50. hidden form: ripening times never met in rearing."""
import torch, infant2 as I
from infant2 import K, DEV
class WT(I.Base):
    drain, effort = .03, 0.
    def start(s): s.base = s.looks(K); c = torch.tensor([7, 8, 9] if s.hid else [4, 5, 6, 10, 11, 12], device=DEV); s.tau = c[s.ri(len(c), s.n)]; s.since = s.tau.clone()
    def sense(s): o = s.order(); s.look = s.base[s.i[:, None], o]; s.food = (o == 0).long().argmax(1); ripe = s.since >= s.tau; s.v = torch.where(o == 0, torch.where(ripe, .4, -.06)[:, None], -.06); s.best = torch.where(ripe, s.food, K); s.probe = (s.t >= 24) & ((s.since == s.tau - 1) | (s.since == s.tau))
    def gain(s, a, e): dv = super().gain(a, e); ate = (e == s.food) & (s.since >= s.tau); s.since = torch.where(ate, 0, s.since + 1); return dv
I.WORLDS['T'] = WT; I.FLOOR['T'] = .68   # one fixed clock for every life
if __name__ == '__main__':
    for hid in (False, True):
        for way in ('answer', 'rest', 'always the food', 'random', 'fixed 5', 'fixed 8', 'fixed 10', 'learns the time'):
            g = torch.Generator(device=DEV).manual_seed(1); n = 3000; I.Base.floor = .2; w = WT(n, g, hid); hit = tot = 0; j = torch.arange(n, device=DEV); lo = torch.full((n,), 4, device=DEV); hi = torch.full((n,), 12, device=DEV); my = torch.full((n,), 99, device=DEV)
            for t in range(I.L):
                w.sense(); f = w.food; k = torch.full((n,), K, device=DEV)
                a = w.best if way == 'answer' else k if way == 'rest' else f if way == 'always the food' else torch.randint(0, K + 1, (n,), generator=g, device=DEV) if way == 'random' else torch.where(my >= int(way.split()[1]), f, k) if 'fixed' in way else torch.where(my >= (lo + hi) // 2, f, k)
                ripe = w.since >= w.tau; tried = a == f; ate = tried & ripe
                hi = torch.where(ate & (my < 90), torch.minimum(hi, my), hi); lo = torch.where(tried & ~ripe, torch.maximum(lo, my + 1), lo); my = torch.where(ate, 0, my + 1); _, _, ok, pr, _ = w.step(a); hit += int((ok & pr).sum()); tot += int(pr.sum())
            I.Base.floor = 0.; w = WT(n, g, hid); my = torch.full((n,), 99, device=DEV); print('hidden' if hid else 'met', f'{way:16s} right {hit / max(tot, 1):.2f}  probes a life {tot / n:.1f}', flush=True)
