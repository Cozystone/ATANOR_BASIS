"""what a learnt hand expects before it has tried (rows: act, columns: place touched), and how fast it learns and forgets.   python tmp/handprior.py FILE .."""
import sys, torch
for f in sys.argv[1:]:
    s = torch.load(f, weights_only=True, map_location='cpu'); L = s['hand.prior']; p = s['hand.pace'].sigmoid()
    print(f.split('/')[-1][:-3], '| diag', ' '.join('%.2f' % float(L[i, i]) for i in range(4)), '| largest other in each of the first three rows', ' '.join('%.2f' % max(float(L[i, j]) for j in range(3) if j != i) for i in range(3)), '| pace %.3f hold %.4f' % (float(p[0]), float(p[1])))
