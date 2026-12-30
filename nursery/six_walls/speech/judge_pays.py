"""judge_pays.py : lines (L) (M) (N) of the living test (lines_life.txt, the ninth)"""
import json, os, numpy as np; BB = [b for b in ('4286', '4283', '4284', '4285') if os.path.exists(f'klife10_{b}_281_pays.json')]; Z = {b: json.load(open(f'klife10_{b}_281_pays.json')) for b in BB}; W = Z[BB[0]]['ways']; H = len(Z[BB[0]]['bel']); mid = H // 2; two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9)
g = lambda b, k, w: np.array(Z[b][k])[mid:, W.index(w)].mean(); f = lambda v: ' '.join('%+.3f' % x for x in v); ff = lambda v: ' '.join('%.3f' % x for x in v)
print('births', BB)
for w in W: print(f'{w:26s} whole {ff([g(b, "bel", w) for b in BB])} | meals {ff([g(b, "eat", w) for b in BB])} | rests {ff([g(b, "rest", w) for b in BB])} | same kind at the door {ff([float(two(np.array(Z[b]["res"])[mid:, 2][:, :, W.index(w)].sum((0, 2)))) for b in BB])}')
for nm, t, e, s, l in (('(L) movers', 'names true', 'names guess fade', 'names', 'loose guess fade'), ('(M) one home', 'names true one', 'names guess one fade', 'names one', 'loose guess one fade')):
    c = np.array([g(b, 'bel', t) - g(b, 'bel', s) for b in BB]); d = np.array([g(b, 'bel', e) - g(b, 'bel', s) for b in BB]); q = np.array([g(b, 'bel', e) - g(b, 'bel', l) for b in BB]); print(f'{nm}: ceiling {f(c)} | grown eye {f(d)} | share of the ceiling {" ".join("%.2f" % x for x in d / c)} | names over loose {f(q)}')
