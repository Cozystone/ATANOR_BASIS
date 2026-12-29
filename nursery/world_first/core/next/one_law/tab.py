"""python tab.py file... : one line a file, mean (lowest..highest) of every named number over the births"""
import sys, numpy as np
only = None; files = []
for a in sys.argv[1:]:
    if a.startswith('only='): only = a[5:].split(',')
    else: files.append(a)
for f in files:
    R = {}; n = 0
    for l in open(f):
        p = l.split(); n += 1
        for a, b in zip(p[1::2], p[2::2]):
            try: R.setdefault(a, []).append(float(b))
            except ValueError: pass
    keys = only or list(R)
    print('%-26s %2d |' % (f.replace('.txt', '').split('/')[-1], n), ' '.join('%s %.2f(%g..%g)' % (k, np.mean(R[k]), min(R[k]), max(R[k])) for k in keys if k in R))
