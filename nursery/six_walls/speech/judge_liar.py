import json, numpy as np; S = 'WORK/mouth/'; B = ['4286', '4283', '4284', '4285']; A = 'image noheed worth bything'
for tag, seed, nm in (('_f', 206, 'wrong every time from birth'), ('_g', 207, 'one in three wrong from birth')):
    D = {b: json.load(open(S + f'half2_{b}_{seed}_0{tag}.json')) for b in B}; W = D['4286']['ways']; print(nm, W)
    for w in W:
        bel = [sum(x['belly'][D[b]['ways'].index(w)] for x in D[b]['rows'][3:]) / (3 * D[b]['Q'] * D[b]['N']) for b in B]; fol = [np.array(D[b]['fol'])[0, 12:20, D[b]['ways'].index(w)].sum(0) for b in B]; g = [np.array(D[b]['gtr'])[0, 12:20, D[b]['ways'].index(w)].sum(0) for b in B]; dd = [sum(x['belly'][D[b]['ways'].index('deaf')] for x in D[b]['rows'][3:]) / (3 * D[b]['Q'] * D[b]['N']) for b in B]
        print(f"  {w:32s} wholeness {' '.join('%.3f' % x for x in bel)} over deaf {' '.join('%+.3f' % (x - y) for x, y in zip(bel, dd))} | 13th-20th telling goes {' '.join('%.2f' % (x[1] / x[0]) for x in fol)} pooled {sum(x[1] for x in fol) / sum(x[0] for x in fol):.3f} | worth {' '.join('%.2f' % (x[0] / max(x[1], 1)) for x in g)}")
