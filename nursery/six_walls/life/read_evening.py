"""the evening's table in one look:  read_evening.py FILE      each brain with a newborn memory: wholeness of the last third in its own order and in the other one, ears shut, and the first other thing with nobody's word in its own order and the other one"""
import sys, re
rows, cur = {}, None
for l in open(sys.argv[1], encoding='utf-8'):
    m = re.match(r'^  (\S+) (newborn memory|with her memory) \| from a third on: (.*)', l)
    if m: cur = m[1]; rows.setdefault(cur, {}); continue
    m = re.match(r'^   (\S) \| (.*)', l)
    if m and cur:
        q = [x.strip() for x in m[2].split('|')]; w = q[0].split(); rows.setdefault(cur, {})[m[1]] = (float(w[-1]), q[13].split()[0], q[12], [x.strip() for x in q[11].split(';')][0], q[8], q[14] if len(q) > 14 else '')
base = {'homen': ('ㅏ', 'ㅑ'), '4284': ('ㅏ', 'ㅑ'), '4283': ('ㅑ', 'ㅏ'), '4285': ('ㅑ', 'ㅏ')}; names = ['whole', 'still core', 'food by lot', 'deaf']
print('%-22s | own  other | deaf  | first other thing, nobody told: own other | told or not: own other | first call, later | eats' % 'brain')
for b, r in rows.items():
    of = b if b in base else ('homen' if '4286' in b else b.split('@')[1].rstrip('n')); o, x = base[of]
    if o not in r: continue
    n = b if '#' not in b else '   ' + of + ' ' + names[int(b.split('#')[1].split('@')[0]) % 4]; g = lambda k, j: r[k][j] if k in r else '-'
    print('%-22s | %.2f %.2f | %s | %s %s | %s %s | %s | %s' % (n, r[o][0], r[x][0], g('ⓓ', 0), r[o][1], r[x][1], r[o][2], r[x][2], r[o][3], r[o][4]))
