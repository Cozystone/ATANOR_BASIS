import sys, numpy as np
from sm import read
e = lambda x: x.std(ddof=1) / len(x) ** .5
for f in sys.argv[1:]:
    R = read('out/%s.txt' % f); b = [x for x in sorted(R) if R[x]['found'] > -1]; v = lambda k: np.array([R[x][k] for x in b])
    s = '%-14s n %d  when it goes to somebody else: a rich one %.4f, a lottery among the others %.4f, difference %+.4f (%.4f)' % (f, len(b), v('found').mean(), v('chance').mean(), (v('found') - v('chance')).mean(), e(v('found') - v('chance')))
    if 'founddull' in R[b[0]]: s += ' ; a dull one %.4f, lottery %.4f, difference %+.4f (%.4f)' % (v('founddull').mean(), v('chancedull').mean(), (v('founddull') - v('chancedull')).mean(), e(v('founddull') - v('chancedull')))
    print(s)
