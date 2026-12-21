"""Seven switches, unassisted (multi14_eval.run without the probes), own seeds, for reference controllers and home12.
usage: python ceil21_run.py <oracle|learn|infer|home12> <color|order> [batches=4] [key=value motor options]"""
import sys, time
from pathlib import Path
from ceil21_lib import *
out = Path('D:/claude-tmp/claude/s/103738729418/scratchpad/ceil21')
BASE = 21122100


@torch.no_grad()
def run(tag, law, batches=4, name=None, **opt):
    if tag == 'home12':
        net, g = parent('home12')
    rows, snaps, logs = [], [], []
    for j in range(batches):
        seed = BASE + 10 * j + int(law == 'order'); n = 512
        w = room(n, seed, law)
        c = Real(net, n, g, 'on') if tag == 'home12' else Ref(w, law, tag, **opt)
        r, sn, lg = [], [], []
        t0 = time.time()
        try:
            sn.append(snapshot(w, law))
            y = play(w, c, 96)[0]; r.append(summarize(y)); lg.append(y[:, :, 3:].numpy().astype(np.uint8))
            seen = [w.map.clone()] if law == 'order' else []
            for k in range(7):
                if law == 'order':
                    rng = torch.Generator(device=M.DEV).manual_seed(seed + 100 + k)
                    while True:
                        m = torch.rand(n, 9, device=M.DEV, generator=rng).argsort(1) % 3
                        dup = (m[None] == torch.stack(seen)).all(-1).any(0)
                        if not dup.any(): break
                    w.map = m; seen.append(m)
                else:
                    change(w, law, seed + 100 + k)
                sn.append(snapshot(w, law))
                y = play(w, c, 96)[0]; r.append(summarize(y)); lg.append(y[:, :, 3:].numpy().astype(np.uint8))
            sn.append(snapshot(w, law))
        finally:
            w.pool.shutdown()
        rows.append(np.stack(r)); snaps.append(np.stack(sn)); logs.append(np.stack(lg))
        print(tag, law, j, 'alive', int(w.alive.sum()), 'first', np.round(rows[-1][:, :, 0].mean(1), 1), round(time.time() - t0), 's', flush=True)
    out.mkdir(exist_ok=True)
    # rows [8 segments (0 = before any switch), individuals, 9 summarize columns]; snaps [9 moments, individuals, SNAP]; touch [8, individuals, 96, (touch, food, harm)]
    np.savez_compressed(out / f'{name or tag}_{law}.npz', rows=np.concatenate(rows, 1), snaps=np.concatenate(snaps, 1), touch=np.concatenate(logs, 1), snap_names=SNAP, base=BASE)


if __name__ == '__main__':
    kw = {}; pos = []
    for a in sys.argv[3:]:
        if '=' in a:
            k, v = a.split('='); kw[k] = v if k == 'name' else float(v)
        else: pos.append(int(a))
    run(sys.argv[1], sys.argv[2], *pos, **kw)
