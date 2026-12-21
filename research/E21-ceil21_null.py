"""Is 'later switches are slower among those alive at switch 7' a survivor effect?  CPU only, reads ceil21_run outputs.
1. first-meal time by switch within bands of the store at the switch (state fixed BEFORE the segment, no look-ahead).
2. null replay: every segment of a simulated individual is drawn at random from the pooled real segments (so nothing can
   change with the switch index and nothing carries over inside an individual except the energy store); energy is
   re-booked (+.3 meal, -.1 harm, -.003 per beat, death at 0) and the same cohort statistic is computed."""
import sys
from pathlib import Path
import numpy as np
from ceil21_stats import out, boot
GAIN, HARM, DRAIN = .3, .1, .003


def replay(store, food, harm):
    """store [N], food / harm [N, 96] -> store after, alive after, beats to first meal while alive (96 if none)."""
    alive = store > 0; first = np.full(len(store), 96)
    for t in range(96):
        f = food[:, t] & alive
        first = np.where((first == 96) & f, t, first)
        store = np.clip(store + GAIN * f - HARM * (harm[:, t] & alive) - DRAIN * alive, 0, 1) * alive
        alive = alive & (store > 0)
    return store, alive, first


def main(name):
    d = np.load(out / f'{name}.npz'); r, s, t = d['rows'], d['snaps'], d['touch']
    food, harm = t[..., 1] > 0, t[..., 2] > 0
    N = r.shape[1]
    print(f'## {name}')
    # check the energy bookkeeping against the real run
    st = np.full(N, .5); al_real = [s[k, :, 0] > 0 for k in range(9)]
    for k in range(8):
        st, al, _ = replay(st, food[k], harm[k])
        print(f' replay check after segment {k}: alive {int(al.sum())} real {int(al_real[k + 1].sum())}, store error {np.abs(st - s[k + 1, :, 1]).max():.4f}')
    print('\n first-meal beats by switch, within bands of the store at the switch (all alive at that switch)')
    bands = [(0, .25), (.25, .5), (.5, .75), (.75, 1.01)]
    print(' | k | ' + ' | '.join(f'store {a:.2f}-{min(b, 1):.2f} (n)' for a, b in bands) + ' |')
    for k in range(1, 8):
        al = r[k, :, 2] > 0; cells = []
        for a, b in bands:
            m = al & (s[k, :, 1] >= a) & (s[k, :, 1] < b)
            cells.append(f'{r[k, m, 0].mean():.1f} ({int(m.sum())})' if m.sum() else '-')
        print(f' | {k} | ' + ' | '.join(cells) + ' |')
    co = r[7, :, 2] > 0
    real = (r[5:8, co, 0].mean(0) - r[1:4, co, 0].mean(0)).mean()
    rng = np.random.default_rng(2112)
    for label, pooled in [('pooled over switches 1-7', True), ('drawn from the same switch index', False)]:
        res = []
        for rep in range(20):
            M_ = 50000; st = np.full(M_, .5); firsts = []; alive_at = []
            for k in range(8):
                if k == 0:
                    src = (np.zeros(M_, int), rng.integers(0, N, M_))
                elif pooled:
                    kk, ii = np.nonzero(r[1:8, :, 2] > 0); j = rng.integers(0, len(kk), M_); src = (kk[j] + 1, ii[j])
                else:
                    ii = np.nonzero(r[k, :, 2] > 0)[0]; src = (np.full(M_, k), ii[rng.integers(0, len(ii), M_)])
                alive_at.append(st > 0)
                st, al, first = replay(st, food[src], harm[src]); firsts.append(first)
            f = np.stack(firsts); c = alive_at[7]
            res.append([(f[5:8, c].mean(0) - f[1:4, c].mean(0)).mean(), c.mean(), f[1:4, c].mean(), f[5:8, c].mean()])
        res = np.array(res)
        print(f'\n null replay ({label}): cohort share {res[:, 1].mean():.3f} (real {co.mean():.3f}); early {res[:, 2].mean():.2f} late {res[:, 3].mean():.2f}; late - early {res[:, 0].mean():+.2f} (range over 20 replays {res[:, 0].min():+.2f} .. {res[:, 0].max():+.2f}); real {real:+.2f}')


if __name__ == '__main__':
    for nm in sys.argv[1:] or ['home12_color', 'home12_order', 'learn_color', 'learn_order', 'oracle_color']:
        main(nm)
