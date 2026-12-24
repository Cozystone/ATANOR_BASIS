import re, collections
ceil = dict(zip('69dfjknrs', (.80, .76, .69, .80, .76, .76, .69, .80, .76))); R = collections.defaultdict(list)
for l in open('trial/solo.out'):
    m = re.search(r'fullsolo([AE]) corr (.) (\d+) (\d+) \S+ \| . (\S+)', l)
    if m: R[m[3], m[2], m[1]].append((int(m[4]), float(m[5])))
def first(x, bar):
    x = sorted(set(x))
    for (u, a), (_, b) in zip(x, x[1:]):
        if a >= bar and b >= bar: return u * 2048 / 1e4
    return None
win = collections.Counter(); ratios = []
for b in ('101', '102'):
    for k in '69dfjknrs':
        a, e = first(R[b, k, 'A'], ceil[k]), first(R[b, k, 'E'], ceil[k]); A, E = a if a is not None else 24.6, e if e is not None else 24.6; ok = (E <= A / 2) and e is not None; win[b] += ok; ratios.append(max(E, .2) / max(A, .2)); print(b, k, 'one-room brain', a, '| lived brain', e, '| last', R[b, k, 'A'][-1][1], R[b, k, 'E'][-1][1], '| half or less' if ok else '')
ratios.sort(); print('half or less:', dict(win), 'median ratio', round(ratios[len(ratios) // 2], 2))
