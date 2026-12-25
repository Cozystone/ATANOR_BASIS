import json
from read import *
z = {r['file'].split('_')[-2]: r for r in json.load(open(os.path.join(E.NUR, 'trial', 'hard4_tp_u600_7', 'lines.json')))}
n = 1200
for b in (4271, 4285):
    t0 = time.time(); r = z[str(b)]; g = infant(b)
    print(b, 'published practice reading: K %.3f Ks %.3f K2 %.3f R %.3f R4 %.3f P %.3f Pn %.3f D %.3f D3 %.3f F %.3f H2 %.3f N %.3f N1 %.3f mark %.3f' % (r['K'][0], r['Kstrict'], r['K2'], r['R'][0], r['R4'], r['P'][0], r['Pnear'], r['D1'][0], r['D1'][1], r['D1'][2], r['H2'], r['N'][0], r['N1'], r['Nmark']))
    say('  K', room_K(g, n, 11)); say('  R', room_R(g, n, 11)); say('  P', room_P(g, n, 11)); say('  D', room_D(g, n, 11)); say('  H', room_H(g, n, 11)); say('  N', room_N(g, n, 11)); say('  clock', clock(g, 400, 11)); print('  sec', round(time.time() - t0), flush=True)
