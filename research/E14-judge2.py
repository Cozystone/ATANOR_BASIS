"""Evaluator side: the frozen repetition-suppression candidate (7bc0ff2, loopflat:4.0) in the design world and in three
other kinds of world, with seeds given by the evaluator. 4 x 512 worlds per arm. The life loop is omit_core.test's."""
import sys
from pathlib import Path
from omit_core import *
from assay import TestRoom

@torch.no_grad()
def life(net, seed, law, arm, n=512):
    fork = arm in ('carry', 'fresh')
    w = World(n, seed) if law == 'color' else TestRoom(n, seed, law, 96 if fork else 0)
    cand = arm in ('cand', 'carry', 'fresh')
    make = lambda: (Learner(n, 'learned'), Doubt(net, n, 'loopflat' if cand else 'off', 4.0 if cand else 0.0))
    g, pl = make()
    h = torch.zeros(n, 128, device=M.DEV); r = h[:, 0]; last = h[:, :9]
    eye = torch.eye(9, device=h.device)
    for t in range(384):
        if arm == 'fresh' and t == 96: g, pl = make()
        x = M.sense9(w.picture(), r, w.store, last, w.body())
        h = net.cell(x, h)
        j = torch.cat([h[:, None].expand(-1, 9, -1), eye.expand(n, -1, -1)], 2)
        z = net.pre(j)[:, :, 480] + pl.predict(h)
        a = z.argmax(1) if arm == 'base' else g.score(x, z).argmax(1)
        al = w.alive.clone()
        last = eye[a] * al[:, None]
        r = 10 * w.step(a)[0]
        pl.learn(a, r, x, al)
    w.pool.shutdown()
    return torch.stack([w.alive.float(), w.meals, w.harms], 1).cpu().numpy()

if __name__ == '__main__':
    seed0, out = int(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    verify(); net = next(models())[2]
    for li, law in enumerate(('color', 'place', 'time', 'order')):
        for arm in (('base', 'gen1', 'cand') if law == 'color' else ('base', 'gen1', 'cand', 'carry', 'fresh')):
            rows = np.concatenate([life(net, seed0 + 1000 * li + 10 * j + (100 if arm in ('carry', 'fresh') else 0), law, arm) for j in range(4)])
            print(law, arm, rows.mean(0), flush=True)
            np.save(out / f'{law}_{arm}.npy', rows)
