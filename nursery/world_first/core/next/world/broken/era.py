import sys, numpy as np
def read(f):
    R = {}
    for l in open('out/%s.txt' % f if '/' not in f else f):
        if l.startswith('ERA life'):
            p = l.split(); b = int(p[2]); d = {p[i]: float(p[i+1]) for i in range(3, len(p), 2)}; R.setdefault(b, []).append(d)
    for b in R: R[b].sort(key=lambda d: d['hour'])
    return R
if __name__ == '__main__':
    which = None
    for f in sys.argv[1:]:
        if f.startswith('@'): which = f[1:]; continue
        R = read(f); n = len(R); T = min(len(x) for x in R.values()); ks = ['known', 'hand', 'rich', 'dull', 'strange', 'silent', 'kept', 'wires', 'slow', 'table', 'level', 'steps']
        A = {k: np.array([[R[b][t][k] for t in range(T)] for b in sorted(R)]) for k in ks}; hr = [R[sorted(R)[0]][t]['hour'] for t in range(T)]
        idx = range(T) if which is None else ([T-1] if which == 'last' else sorted(set(np.linspace(0, T-1, int(which)).astype(int))))
        print('==', f, 'births', n)
        for t in idx: print('  hour %6.1f' % hr[t], ' '.join('%s %.3f (%.3f)' % (k, A[k][:, t].mean(), A[k][:, t].std(ddof=1) / n ** .5) for k in ks))
