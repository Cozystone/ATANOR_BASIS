import json, os, numpy as np; S = 'WORK/mouth/'; A = 'image noheed worth bything'; b0 = None
for k in ('b', '0', '4', '8', '2', '6', '10'):
    f = S + f'half2_4286_208_0_l{k}.json'
    if not os.path.exists(f): continue
    d = json.load(open(f)); r = np.array(d['res']); m, q = d['ways'].index(A), d['ways'].index('deaf'); bel = [sum(x['belly'][j] for x in d['rows'][3:]) / (3 * d['Q'] * d['N']) for j in (m, q)]; one = (r[4, :, m] + r[4, :, q]) / 2; b0 = one[1:].mean() if b0 is None else b0
    print(f"{'as born' if k == 'b' else 'copy ' + k:8s} | fed her once, there again after 1 2 4 8 looks: {' '.join('%.3f' % v for v in one[1:])} mean {one[1:].mean():.3f} ({one[1:].mean() - b0:+.3f}) | told, 1 2 4 looks: {' '.join('%.3f' % v for v in r[0, 1:4, m])} | no word {r[3, 1:4].mean():.3f} | wholeness {bel[0]:.3f}, deaf {bel[1]:.3f}")
