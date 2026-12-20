"""Evaluator side: E15 sealed readout of the joint candidate (joint4_final.pt, id 11651b4e...).
    python judge15.py <seed colour> <seed long> <seed kinds> <output folder> <part ...>
Parts: color (384 beats, six arms, with logs), long (1152 beats), kinds (place / time / order, with carry and fresh).
The candidate's code is used unchanged; only seeds and the output folder are the evaluator's."""
import sys
from pathlib import Path
from joint4_check import *

if __name__ == '__main__':
    sa, sb, sc = (int(v) for v in sys.argv[1:4])
    out = Path(sys.argv[4]); out.mkdir(parents=True, exist_ok=True)
    ident = json.loads((dst / 'vital5_long.json').read_text())
    assert hashlib.sha256((dst / 'vital5_long.pt').read_bytes()).hexdigest() == ident['vital5_long.pt'] == '153e4fe885cc2ebfe37ae8fcaf944da1e55be5713725f697525c9ed74b8a2762'
    assert hashlib.sha256((dst / 'resume601_origin.pt').read_bytes()).hexdigest() == ident['resume601_origin.pt']
    assert ident['id'] == '2cfd32ebc506f46d3a482ca1120c50c8ed945dd7a2c3f9d62dba0c862aacfe61'
    net = birth()
    m = model(net, dst / 'vital5_long.pt')
    prev = model(net, dst / 'joint4_final.pt')
    plain = Synapses(net)                                   # the unchanged u600 through the same life loop
    def go(tag, mm, arm, seed, **kw):
        ls, ys = [], []
        for j in range(4):
            l, y = run(net, mm, arm, seed + 10 * j, **kw)
            ls.append(np.asarray(l)); ys.append(np.asarray(y))
        y = np.concatenate(ys)
        print(tag, float(y.mean()), flush=True)
        np.savez_compressed(out / f'{tag}.npz', log=np.concatenate(ls), y=y)
    for part in sys.argv[5:]:
        if part == 'color':
            import omit_diag as o
            o.dst = out
            for arm in ('base', 'gen1', 'manual'):
                ls, ys = [], []
                for j in range(4):
                    o.diagnostic(net, sa + 10 * j, arm)
                    with np.load(out / f'omit_{sa + 10 * j}_{arm}.npz') as z:
                        ls.append(z['log']); ys.append(z['y'][:, 0])
                    (out / f'omit_{sa + 10 * j}_{arm}.npz').unlink()
                y = np.concatenate(ys)
                print('color', arm, float(y.mean()), flush=True)
                np.savez_compressed(out / f'color_{arm}.npz', log=np.concatenate(ls), y=y)
            for arm in ('off', 'loop', 'on'):
                go(f'color_{arm}', m, arm, sa)
            go('color_prev', prev, 'on', sa)
        if part == 'long':
            go('long_base', plain, 'off', sb, T=1152)
            for arm in ('off', 'loop', 'on'):
                go(f'long_{arm}', m, arm, sb, T=1152)
        if part == 'kinds':
            for li, law in enumerate(('place', 'time', 'order')):
                s = sc + 1000 * li
                go(f'{law}_base', plain, 'off', s, law=law)
                for arm in ('off', 'loop', 'on'):
                    go(f'{law}_{arm}', m, arm, s, law=law)
                go(f'{law}_carry', m, 'on', s + 100, law=law, transfer='carry')
                go(f'{law}_fresh', m, 'on', s + 100, law=law, transfer='fresh')
