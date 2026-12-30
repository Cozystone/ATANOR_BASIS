import sys, types, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import npload, numpy as np
t = types.ModuleType('torch'); t.load = lambda p, **k: npload.load(p); sys.modules['torch'] = t; import walk_read as W
for nm in sys.argv[1:]:
    w = W.Walk(os.path.join(os.path.dirname(os.path.abspath(__file__)), nm)); print('==', nm)
    for a in range(len(w.BR)):
        e, v, op = w.first(a); u, vu, _ = w.use(a); k_ = np.nanmean(w.cost(a, 0, 6, 24)[0], 1).mean(); d_ = np.nanmean(w.cost(a, 1, 6, 24)[0], 1).mean(); se = vu.sum() ** .5 / len(u); wh = [np.mean([o['whole'][:, a * w.n + x: a * w.n + x + w.N].mean() for o in w.d['out']]) for x in (0, w.N)]
        print(f"{str(w.BR[a])[-26:]:27s} first hour {e.mean():5.1f} (+-{v.sum() ** .5 / len(e):.1f}) | glasses 7 to 24: law kept {k_:5.1f}, law dealt anew {d_:5.1f} | use {u.mean():+5.1f} (+-{se:.1f}) = share {u.mean() / max(d_ - 5, .5):+.2f} (+-{se / max(d_ - 5, .5):.2f}) | whole kept {wh[0]:.3f} dealt {wh[1]:.3f}")
