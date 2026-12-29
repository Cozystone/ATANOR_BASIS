import sys, numpy as np
for f in sys.argv[1:]:
    R = [list(map(float, l.split()[2:])) for l in open(f) if l.startswith('ERAS')]
    A = np.array(R)
    print('%-22s n %d | known of 12 at the end of each era: %s | first %.2f last %.2f mean of all %.2f (%.2f)' % (f.split('/')[-1], len(A), ' '.join('%.1f' % x for x in A.mean(0)), A[:, 0].mean(), A[:, -1].mean(), A.mean(), A.mean(1).std(ddof=1) / len(A) ** .5))
