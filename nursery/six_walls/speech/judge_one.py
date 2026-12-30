"""judge_one.py [TAG DICE PRE] : the lines (A) (B) (C) of the twins who never moved (lines_life.txt, the fifth)"""
import json, sys, numpy as np; TAG, DICE, PRE = (sys.argv[1:] + ['_one', '241', 'klife5'][len(sys.argv) - 1:])[:3]; Z = {}
for b in ('4286', '4283', '4284', '4285'):
    try: Z[b] = json.load(open(f'{PRE}_{b}_{DICE}{TAG}.json'))
    except FileNotFoundError: print('not there yet', b)
two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9); W = Z[list(Z)[0]]['ways']; H = len(Z[list(Z)[0]]['res']); mid = H // 2; r = {b: np.array(Z[b]['res']) for b in Z}      # doors, exam, choice, way, life
def sh(b, w, x, lo, hi): q = r[b][lo:hi, x][:, :, W.index(w)]; return float(two(q.sum((0, 2)))), float(np.std([two(q[:, :, a].sum(0)) for a in range(q.shape[2])]) / q.shape[2] ** .5)
for x, nm in ((2, 'FOOD'), (0, 'CALL'), (1, 'not called')):
    for w in W: print(f'{nm:10s} {w:18s} | ' + ' | '.join('%s first two %.2f late %.3f (+-%.3f)' % (b, sh(b, w, x, 0, 2)[0], *sh(b, w, x, mid, H)) for b in Z))
print('named touches in all'); [print(f'  {w:18s} ' + ' '.join('%.0f' % Z[b]['named'][-1][W.index(w)] for b in Z)) for w in W]; print('wholeness, late'); [print(f'  {w:18s} ' + ' '.join('%.3f' % np.array(Z[b]['bel'])[mid:, W.index(w)].mean() for b in Z)) for w in W]
def pair(b, w, v, x=2):      # paired over the lives: late share of w less late share of v, and its wobble (jack-knife over lives)
    q = r[b][mid:, x]; a, c = q[:, :, W.index(w)].sum(0), q[:, :, W.index(v)].sum(0); n = a.shape[1]; f = lambda m: float(two(a[:, m].sum(1)) - two(c[:, m].sum(1))); al = np.arange(n); j = np.array([f(al != k) for k in al]); return f(al), float(((n - 1) / n * ((j - j.mean()) ** 2).sum()) ** .5)
g = 'names guess'; say = lambda w, v: ' '.join('%+.3f(%.3f)' % pair(b, w, v) for b in Z)
print('(A) mover less one home            ', say(g, g + ' one'), [pair(b, g, g + ' one')[0] > .05 for b in Z]); print('(B) one home, names less loose names', say(g + ' one', 'loose guess one'), [pair(b, g + ' one', 'loose guess one')[0] > .10 for b in Z]); print('(C) mover less one home emptied     ', say(g, g + ' onew'), '| emptied less memory goes on', say(g + ' onew', g + ' one'))
