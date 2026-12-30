# what she says while the food stands under a glass:  read_glass.py FILE ..      share of those looks at which she says something, and how much of what she says is the food ; wholeness beside it
import sys, re
D = 'WORK/life_home/'; names = ['whole', 'still core', 'food by lot', 'deaf']
for f in sys.argv[1:]:
    R, cur, seen = {}, None, []
    for l in open(D + f, encoding='utf-8'):
        m = re.match(r'^  (\S+) (newborn memory|with her memory) \| from', l)
        if m: cur = m[1].split('/')[-1] + ('' if m[2][0] == 'n' else ' *'); R.setdefault(cur, {}); seen.append(cur); continue
        m = re.match(r'^   (\S) \| (.*)$', l)
        if m and cur:
            c = m[2].split(' | '); w = [float(x) for x in c[0].split()]; s = [float(x) if x not in ('-', 'nan') else float('nan') for x in (c[5].split() + ['-'])[:2]]; R[cur].setdefault(m[1], (w[-1], float(c[4]), *s))
    print('==', f, '  letter: wholeness of the last third | food under a glass | says something then | and it is the food')
    for k in dict.fromkeys(seen): print('  %-18s' % k, '   '.join('%s %.2f | %.2f | %.2f %.2f' % (l, *v) for l, v in R[k].items() if l in 'ㅏㅑㄷⓢⓡⓣⓤⓓ'))
