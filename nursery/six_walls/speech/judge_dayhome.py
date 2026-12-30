"""judge_dayhome.py : reads half2_{BIRTH}_209_0_d{born,w8,w12,lot,deaf}.json against lines_dayhome.txt"""
import json, os, numpy as np; S = 'WORK/mouth/'; B = ['4286', '4283', '4284', '4285']; C = ['born', 'w8', 'w12', 'lot', 'deaf']; A = 'image noheed worth bything'; NM = dict(born='as born', w8='a day, whole', w12='a day and a half, whole', lot='... no order there', deaf='... deaf there')
D = {(b, c): json.load(open(S + f'half2_{b}_209_0_d{c}.json')) for b in B for c in C if os.path.exists(S + f'half2_{b}_209_0_d{c}.json')}; f = lambda x: ' '.join('%.3f' % v if v == v else '  -  ' for v in x)
def bel(b, c, w):
    d = D.get((b, c)); return float('nan') if d is None or w not in d['ways'] else sum(x['belly'][d['ways'].index(w)] for x in d['rows'][3:]) / (3 * d['Q'] * d['N'])
def ex(b, c, kd, ds, w=A): d = D.get((b, c)); return float('nan') if d is None else float(np.mean([np.array(d['res'])[kd, q, d['ways'].index(w)] for q in ds]))
two = {b: bel(b, 'born', 'two') for b in B}; print('births', *B, '| two notes', f(two[b] for b in B)); G, H, O = {}, {}, {}
for c in C:
    a = np.array([bel(b, c, A) for b in B]); G[c] = np.array([two[b] for b in B]) - a; H[c] = np.array([bel(b, c, A + ' ceilhand') for b in B]) - a; O[c] = np.array([bel(b, c, A + ' ceilown') for b in B]) - a
    print(f"{NM[c]:26s} | wholeness {f(a)} | gap to the notes {f(G[c])} mean {np.nanmean(G[c]):.3f} | filled by going to the told {f(H[c])} mean {np.nanmean(H[c]):.3f} | by going back to her own meal {f(O[c])} mean {np.nanmean(O[c]):.3f} | deaf {f(bel(b, c, 'deaf') for b in B)}")
print('the exam: told, goes there 1 2 4 looks later | fed her once, 1 2 4 8 looks later | no word, 1 2 4')
for c in C: print(f"{NM[c]:26s} | {f(ex(b, c, 0, (1, 2, 3)) for b in B)} | {f(ex(b, c, 4, (1, 2, 3, 4)) for b in B)} | {f(ex(b, c, 3, (1, 2, 3)) for b in B)}")
for c in C[1:]:
    d = G['born'] - G[c]; ok = d[~np.isnan(d)]
    if len(ok): print(f"{NM[c]:26s} | the gap is smaller by {f(d)} mean {ok.mean():.3f}: {'SMALLER' if ok.mean() > .03 and (ok > .015).sum() >= 3 else 'NOT SMALLER' if ok.mean() < .015 else 'not known'} | what is still lost on the told side is smaller by {f(H['born'] - H[c])}, on the side of her own meal by {f(O['born'] - O[c])}")
