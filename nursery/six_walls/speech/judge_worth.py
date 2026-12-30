"""judge_worth.py [PRE TAG DICE] : lines (F) (G) (H) of the worth of names (lines_life.txt, the seventh)"""
import json, sys, numpy as np; PRE, TAG, DICE = (sys.argv[1:] + ['klife7', '_worth', '251'][len(sys.argv) - 1:])[:3]; Z = {b: json.load(open(f'{PRE}_{b}_{DICE}{TAG}.json')) for b in ('4286', '4283', '4284', '4285')}
two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9); W = Z['4286']['ways']; H = len(Z['4286']['res']); mid = H // 2; r = {b: np.array(Z[b]['res']) for b in Z}
def sh(b, w, x, lo, hi): q = r[b][lo:hi, x][:, :, W.index(w)]; return float(two(q.sum((0, 2))))
def goes(b, w): q = r[b][mid:, 2][:, :, W.index(w)].mean((0, 2)); return float(q[0] + q[1])
for x, nm in ((2, 'FOOD'), (0, 'CALL')): [print(f'{nm:5s} {w:28s} first two ' + ' '.join('%.2f' % sh(b, w, x, 0, 2) for b in Z) + ' | late ' + ' '.join('%.3f' % sh(b, w, x, mid, H) for b in Z) + (' | goes to either ' + ' '.join('%.2f' % goes(b, w) for b in Z) if x == 2 else '')) for w in W]
[print(f'living {w:28s} whole ' + ' '.join('%.3f' % np.array(Z[b]['bel'])[mid:, W.index(w)].mean() for b in Z) + ' | meals ' + ' '.join('%.3f' % np.array(Z[b]['eat'])[mid:, W.index(w)].mean() for b in Z)) for w in W]
L = lambda w: np.array([sh(b, w, 2, mid, H) for b in Z]); n, nw, c, cw, tw, lw, dw = W[:7]; f = lambda v: ' '.join('%+.3f' % x for x in v)
print('(F) cross mended', ' '.join('%.3f' % x for x in L(cw)), '| over unmended', f(L(cw) - L(c)), [bool(a > .5 and a - b > .15) for a, b in zip(L(cw), L(c))]); print('(G) names mended less names', f(L(nw) - L(n)), [bool(x > -.03) for x in L(nw) - L(n)]); print('(H) names mended less deaf mended', f(L(nw) - L(dw)), [bool(x > .05) for x in L(nw) - L(dw)])
