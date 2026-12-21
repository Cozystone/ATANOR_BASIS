"""Tables for ceil21_run outputs. usage: python ceil21_stats.py [names...]  (default: every <tag>_<law>.npz in the output folder)"""
import sys, json
from pathlib import Path
import numpy as np
out = Path('D:/claude-tmp/claude/s/103738729418/scratchpad/ceil21')


def boot(x, seed=21, B=10000):
    rng = np.random.default_rng(seed); n = len(x)
    m = x[rng.integers(0, n, (B, n))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(name):
    d = np.load(out / f'{name}.npz'); r, s, t = d['rows'], d['snaps'], d['touch']
    names = list(d['snap_names']); col = lambda k, nm: s[k, :, names.index(nm)]
    lines = [f'## {name}  (individuals {r.shape[1]})', '', '| k | alive at start | ate within 96 | beats to first meal | store at switch | gap to food at switch (m) | bearing error (rad) | meals in the 96 | non-food touches in the 96 |', '|---|---|---|---|---|---|---|---|---|']
    res = dict(by_switch=[])
    for k in range(1, 8):
        al = r[k, :, 2] > 0
        assert np.array_equal(al, col(k, 'alive') > 0)
        row = [int(al.sum()), r[k, al, 1].mean(), r[k, al, 0].mean(), col(k, 'store')[al].mean(), col(k, 'gap_to_food')[al].mean(), col(k, 'bearing_err')[al].mean(),
               t[k, al, :, 1].sum(1).mean(), (t[k, al, :, 0].sum(1) - t[k, al, :, 1].sum(1)).mean()]
        res['by_switch'].append([float(v) for v in row])
        lines.append(f'| {k} | {row[0]} | {row[1]:.3f} | {row[2]:.2f} | {row[3]:.3f} | {row[4]:.2f} | {row[5]:.2f} | {row[6]:.2f} | {row[7]:.2f} |')
    co = r[7, :, 2] > 0
    lines += ['', f'Cohort alive at the start of switch 7: {int(co.sum())}', '', '| k | ate within 96 | beats to first meal | store at switch | gap to food (m) |', '|---|---|---|---|---|']
    for k in range(1, 8):
        lines.append(f'| {k} | {r[k, co, 1].mean():.3f} | {r[k, co, 0].mean():.2f} | {col(k, "store")[co].mean():.3f} | {col(k, "gap_to_food")[co].mean():.2f} |')
    if co.sum() > 1:
        for nm, c in [('beats to first meal', 0), ('ate within 96', 1)]:
            e = r[1:4, co, c].mean(0); l = r[5:8, co, c].mean(0); m, lo, hi = boot(l - e)
            res[nm] = dict(early=float(e.mean()), late=float(l.mean()), diff=m, lo=lo, hi=hi)
            lines.append(f'\n{nm}: early three {e.mean():.3f}, late three {l.mean():.3f}, late - early {m:+.3f} (paired bootstrap 95% {lo:+.3f} .. {hi:+.3f})')
        for nm in ['store', 'gap_to_food']:
            e = np.mean([col(k, nm)[co] for k in (1, 2, 3)], 0); l = np.mean([col(k, nm)[co] for k in (5, 6, 7)], 0); m, lo, hi = boot(l - e)
            res[nm] = dict(early=float(e.mean()), late=float(l.mean()), diff=m, lo=lo, hi=hi)
            lines.append(f'\n{nm} at switch: early three {e.mean():.3f}, late three {l.mean():.3f}, late - early {m:+.3f} (95% {lo:+.3f} .. {hi:+.3f})')
    return '\n'.join(lines), res


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(p.stem for p in out.glob('*.npz') if not p.stem.startswith('smoke'))
    text, js = [], {}
    for nm in names:
        a, b = table(nm); text.append(a); js[nm] = b
    (out / 'ceil21_tables.md').write_text('\n\n'.join(text), encoding='utf8'); (out / 'ceil21_tables.json').write_text(json.dumps(js, indent=1))
    print('\n\n'.join(text))
