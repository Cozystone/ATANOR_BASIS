import sys, numpy as np

def read(f):
    R = {}
    for l in open(f):
        p = l.replace('|', ' ').split()
        if len(p) < 10:
            continue
        d = {}
        i = 1
        while i < len(p) - 1:
            try:
                d[p[i]] = float(p[i + 1])
            except ValueError:
                i += 1
                continue
            if i + 3 < len(p) and p[i + 2] == 'of':
                d[p[i] + '_of'] = float(p[i + 3])
                i += 4
            else:
                i += 2
        R[int(p[0])] = d
    return R

if __name__ == '__main__':
    base = None
    for f in sys.argv[1:]:
        R = read(f)
        if not R:
            print(f, 'empty')
            continue
        v = lambda k: np.array([R[b].get(k, np.nan) for b in sorted(R)])
        n = len(R)
        e = lambda k: v(k).std(ddof=1) / n ** .5 if n > 1 else 0
        if base is None:
            base = R
        common = sorted(set(R) & set(base))
        df = np.array([base[b]['known'] - R[b]['known'] for b in common])
        dw = np.array([base[b]['walks'] - R[b]['walks'] for b in common])
        se = lambda x: x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else 0
        print('%-26s n %d | known %.2f (%.2f) of %.0f short cue %.2f walks %.2f (%.2f) inside %.3f | fit20 %.1f fit6 %.1f | rich %.2f late %.2f dull %.2f late %.2f keeps %.2f bad %.3f silent %.2f change %.2f moved %.3f | first minus this: known %+.2f (%.2f) walks %+.2f (%.2f)' % (
            f.replace('\\', '/').split('/')[-1], n, v('known').mean(), e('known'), v('known_of').mean(), v('known6').mean(), v('walks').mean(), e('walks'), v('inside').mean(), v('fit20').mean(), v('fit6').mean(),
            v('rich').mean(), v('laterich').mean(), v('dull').mean(), v('latedull').mean(), v('keptrich').mean(), v('keptbad').mean(), v('silent').mean(), v('change').mean(), v('moved').mean(), df.mean(), se(df), dw.mean(), se(dw)))
