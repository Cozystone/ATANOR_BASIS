import sys, re
cur = None; names = ['whole', 'still core', 'food by lot', 'deaf']; own = {'homen': 1, '4286': 1, '4284': 1, '4283': -1, '4285': -1}
print('%-20s | %-44s | %-44s | %-44s' % ('brain, newborn memory', 'food by lot (what the links bring)', 'red-yellow-blue home', 'red-blue-yellow home')); R = {}
for l in open(sys.argv[1], encoding='utf-8'):
    m = re.match(r'^  (\S+) (newborn memory|with her memory) \| from', l)
    if m: cur = m[1]; R.setdefault(cur, {}); continue
    m = re.match(r'^   (\S) \|.*goes on red-yellow-blue: from red (\S+) yellow (\S+) blue (\S+), order with the liking taken out (\S+) \(\+-(\S+)\)', l)
    if m and cur: R[cur][m[1]] = [float(x) for x in m.groups()[1:]]
base = {}
for b, r in R.items():
    of = b if '#' not in b else b.split('@')[1].rstrip('n').replace('4286', 'homen'); n = b if '#' not in b else '   ' + of + ' ' + names[int(b.split('#')[1].split('@')[0]) % 4]
    if '#' not in b: base[b] = r
    s = own[of]; d = (r['ㄷ'][3] - base[of]['ㄷ'][3]) * s if 'ㄷ' in r else 0; e = (r['ㄷ'][4] ** 2 + base[of]['ㄷ'][4] ** 2) ** .5
    print('%-20s | %s | %s' % (n, ' | '.join('%.2f %.2f %.2f  order %+.2f (+-%.2f)      ' % tuple(r[k]) if k in r else '-' for k in 'ㄷㅏㅑ'), '' if '#' not in b else 'towards her own order, against birth: %+.2f (+-%.2f)%s' % (d, e, ' *' if d > 2 * e else '')))
