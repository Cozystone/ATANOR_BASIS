"""Evaluator side: E18 sealed readout of the core reared in changing homes (home12.pt + home12_refit.pt).
    python judge18.py <seed colour> <seed long> <seed kinds> <seed switch> <output folder> <part ...> [n]
Parts: color, kinds, long, switch. The candidate's code is used unchanged; only seeds and the output folder are mine."""
import sys
from pathlib import Path
from joint4_check import *
from home12 import Switch
from joint4 import life

if __name__ == '__main__':
    sa, sb, sc, sd = (int(v) for v in sys.argv[1:5])
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True)
    parts = [p for p in sys.argv[6:] if not p.isdigit()]
    N = next((int(p) for p in sys.argv[6:] if p.isdigit()), 512)
    sha = lambda f: hashlib.sha256((dst / f).read_bytes()).hexdigest()
    assert sha('home12.pt') == '10ad4ff4b5f428d88726f783a55c1041796866d53c96a16432e9e1d3786c5c38'
    assert sha('home12_refit.pt') == '82a98d5c6f3c26707ce6e5e5d7ca0ee17fd33071504ee5881ff0d1cd9b68d35c'
    assert sha('vital5_long.pt') == '153e4fe885cc2ebfe37ae8fcaf944da1e55be5713725f697525c9ed74b8a2762'
    old = birth()                                            # u600
    new = birth(); new.load_state_dict(torch.load(dst / 'home12.pt', map_location=M.DEV, weights_only=True))
    par = model(old, dst / 'vital5_long.pt')                 # generation-2 candidate so far
    cand = model(new, dst / 'home12_refit.pt')               # new core + regrown organ
    graft = model(new, dst / 'vital5_long.pt')               # new core + old organ
    def go(tag, net, mm, arm, seed, T=384, **kw):
        ls, ys = [], []
        for j in range(4):
            l, y = run(net, mm, arm, seed + 10 * j, n=N, T=T, **kw)
            ls.append(np.asarray(l)); ys.append(np.asarray(y))
        y = np.concatenate(ys)
        print(tag, float(y.mean()), flush=True)
        np.savez_compressed(out / f'{tag}.npz', log=np.concatenate(ls), y=y)
    for part in parts:
        if part == 'color':
            for tag, net, mm, arm in (('par_on', old, par, 'on'), ('par_off', old, par, 'off'), ('new_on', new, cand, 'on'),
                                      ('new_off', new, cand, 'off'), ('new_loop', new, cand, 'loop'), ('graft_on', new, graft, 'on')):
                go(f'color_{tag}', net, mm, arm, sa)
        if part == 'kinds':
            for li, law in enumerate(('place', 'time', 'order')):
                s = sc + 1000 * li
                go(f'{law}_base', old, par, 'off', s, law=law)
                go(f'{law}_par_on', old, par, 'on', s, law=law)
                for arm in ('off', 'loop', 'on'):
                    go(f'{law}_new_{arm}', new, cand, arm, s, law=law)
                go(f'{law}_carry', new, cand, 'on', s + 100, law=law, transfer='carry')
                go(f'{law}_fresh', new, cand, 'on', s + 100, law=law, transfer='fresh')
        if part == 'long':
            for tag, net, mm, arm in (('par_on', old, par, 'on'), ('new_on', new, cand, 'on'), ('new_off', new, cand, 'off'), ('new_loop', new, cand, 'loop')):
                go(f'long_{tag}', net, mm, arm, sb, T=1152)
        if part == 'switch':                                  # natural life, food role changes once at beat 64..128, nobody refills
            for tag, net, mm, arm in (('base', old, par, 'off'), ('par_on', old, par, 'on'), ('new_off', new, cand, 'off'), ('new_on', new, cand, 'on')):
                rows = []
                for j in range(4):
                    w = Switch(N, sd + 10 * j)
                    h = []
                    with torch.no_grad():
                        if arm == 'off':
                            M.roll(net, w, beat=lambda b: h.append(torch.stack([b.al, w.meals], 1)))
                        else:
                            l, y = life(net, mm, arm, sd + 10 * j, N, 384, w, None, False)
                    cut = w.cut; ix = np.arange(N)
                    if arm == 'off':
                        z = torch.stack(h, 1).cpu().numpy()
                        alive, meals = z[:, :, 0], z[:, :, 1]
                    else:
                        l = np.asarray(l); alive = l[:, :, 0]; meals = None
                        np.savez_compressed(out / f'switch_{tag}_{j}_log.npz', log=l, cut=cut, food=w.nextfood)
                    try: w.pool.shutdown()
                    except Exception: pass
                    if meals is not None:
                        m0 = meals[ix, cut - 1]
                        rows.append(np.column_stack([alive[ix, cut], meals[ix, np.minimum(cut + 95, meals.shape[1] - 1)] > m0, meals[:, -1] > m0, alive[:, -1]]))
                    else:
                        rows.append(np.column_stack([alive[ix, cut], np.full(N, np.nan), np.full(N, np.nan), alive[:, -1]]))
                a = np.concatenate(rows)
                print('switch', tag, np.nanmean(a, 0), flush=True)
                np.savez_compressed(out / f'switch_{tag}.npz', a=a)
