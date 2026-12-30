# across brains: does living well go with calling the covered food by its right name?   glass_and_whole.py   (reads the four finished tables of the first day)
import re, numpy as np
D = 'WORK/life_home/'
def rd(f):
    R, cur = {}, None
    for l in open(D + f, encoding='utf-8'):
        m = re.match(r'^  (\S+) (newborn memory|with her memory) \| from', l)
        if m: cur = m[1].split('/')[-1]; R.setdefault(cur, {}); continue
        m = re.match(r'^   (\S) \| (.*)$', l)
        if m and cur:
            c = m[2].split(' | '); s = c[5].split()
            if len(s) == 2 and '-' not in s: R[cur].setdefault(m[1], (float(c[0].split()[-1]), float(c[4]), float(s[0]), float(s[1])))
    return R
if __name__ == '__main__':
    for f in ('day1_ring_d8.txt', 'day1_order_d8.txt', 'day1_evening_d8.txt', 'day1_evening_d82.txt'):
        R = rd(f); out = []
        for lets in ('ㅏㅑ', 'ㄷ', 'ⓓ'):
            X = [(v[0], v[2], v[3]) for k, q in R.items() for l, v in q.items() if l in lets]
            if len(X) > 5: X = np.array(X); out.append(f"{lets}: {len(X)} rows, wholeness with 'the word is the food' r={np.corrcoef(X[:,0], X[:,2])[0,1]:+.3f}, with 'says something' r={np.corrcoef(X[:,0], X[:,1])[0,1]:+.3f}")
        print(f, ' | '.join(out))
    R = rd('day1_order_d8.txt'); V = [v for q in R.values() for l, v in q.items() if l in 'ㅏㅑㄷ']
    for lo, hi in ((0, .46), (.46, .6), (.6, 1)): a = [v[0] for v in V if lo <= v[3] < hi]; print(f'order table, right word {lo:.2f}-{hi:.2f}: {len(a)} rows, wholeness {min(a):.2f} to {max(a):.2f}')
