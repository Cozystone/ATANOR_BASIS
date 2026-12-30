"""judge_fade.py : the lines (D) (E) of the paling sheet (lines_life.txt, the sixth), klife6_*_243_fade.json"""
import json, sys, numpy as np; Z = {b: json.load(open(f'klife6_{b}_243_fade.json')) for b in ('4286', '4283', '4284', '4285')}
two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9); W = Z['4286']['ways']; H = len(Z['4286']['res']); mid = H // 2; r = {b: np.array(Z[b]['res']) for b in Z}
def sh(b, w, x, lo, hi): q = r[b][lo:hi, x][:, :, W.index(w)]; return float(two(q.sum((0, 2)))), float(np.std([two(q[:, :, a].sum(0)) for a in range(q.shape[2])]) / q.shape[2] ** .5)
for x, nm in ((2, 'FOOD'), (0, 'CALL')):
    for w in W: print(f'{nm:6s} {w:22s} | ' + ' | '.join('%s first two %.2f late %.3f (+-%.3f)' % (b, sh(b, w, x, 0, 2)[0], *sh(b, w, x, mid, H)) for b in Z))
print('wholeness, late'); [print(f'  {w:22s} ' + ' '.join('%.3f' % np.array(Z[b]['bel'])[mid:, W.index(w)].mean() for b in Z) + ' | meals ' + ' '.join('%.3f' % np.array(Z[b]['eat'])[mid:, W.index(w)].mean() for b in Z)) for w in W]
def pair(b, w, v, x=2):
    q = r[b][mid:, x]; a, c = q[:, :, W.index(w)].sum(0), q[:, :, W.index(v)].sum(0); n = a.shape[1]; f = lambda m: float(two(a[:, m].sum(1)) - two(c[:, m].sum(1))); al = np.arange(n); j = np.array([f(al != k) for k in al]); return f(al), float(((n - 1) / n * ((j - j.mean()) ** 2).sum()) ** .5)
m, o, p = 'names guess', 'names guess one', 'names guess one fade'; say = lambda w, v: ' '.join('%+.3f(%.3f)' % pair(b, w, v) for b in Z)
print('(D) one home paling less one home', say(p, o), '| less the mover', say(p, m), [pair(b, p, o)[0] > .04 and pair(b, p, m)[0] > -.05 for b in Z]); print('(E) less loose names', say(p, 'loose guess one fade'), [pair(b, p, 'loose guess one fade')[0] > .10 for b in Z], '| less deaf', say(p, 'deaf guess one fade')); print('(A) again, new dice: mover less one home', say(m, o))
