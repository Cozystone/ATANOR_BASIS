"""Reads the exam sheets in tmp/ex and prints the numbers of the fixed lines (20:06, 21:42, 22:25), nothing else."""
import os, re, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'tmp/ex'; r = lambda n: open(f'{D}/{n}.txt').read() if os.path.exists(f'{D}/{n}.txt') and os.path.getsize(f'{D}/{n}.txt') > 500 else ''
nums = lambda s: [float(x) for x in re.findall(r'(?<![\w.])-?\d\.\d{2,4}(?!\d)', s)]
def rooms(t):
    out = []
    for l in t.splitlines():
        m = re.match(r'\s+room (\d+): beats 1-8 (.*) \| 9-24 (.*) \| last quarter (.*)', l)
        if m: a, b, c = map(nums, m.groups()[1:]); out.append([[(8 * x + 16 * y) / 24 for x, y in zip(a, b)], c, a])
    return out
home = lambda t: [nums(x) for x in re.search(r'HOME AGAIN: beats 1-8 (.*) \| 9-24 (.*)', t).groups()] if t else None
new = lambda t: [nums(x) for x in re.search(r'never seen, right after: beats 1-8 (.*) \| 9-24 (.*)', t).groups()] if t else None
f = lambda x: ' '.join(f'{v:+.3f}' if v < 0 or x is None else f'{v:.3f}' for v in x); mean = lambda q: [sum(x) / len(x) for x in zip(*q)]; sub = lambda a, b: [x - y for x, y in zip(a, b)]
print('(na) four rooms, home again'); 
for a in ('main', 'mute', 'shift', 'norule'):
    t = r('b_home4' + ('' if a == 'main' else '_' + a))
    if t: R = rooms(t); print(f'  {a:7s} home 1-8 {f(home(t)[0])} | never seen {f(new(t)[0])} | gain {f(sub(home(t)[0], new(t)[0]))} | last quarter, room 4 less room 1 {f(sub(R[3][1], R[0][1]))}')
print('(da) twelve rooms of one kind: first 24 beats, last three rooms less first three')
tab = {}
for a in ('main', 'nonight', 'dice', 'mute', 'norule'):
    G = []
    for k in range(4):
        t = r(f'c_k{k}_{a}')
        if not t: continue
        R = rooms(t); first, last = mean([x[0] for x in R[:3]]), mean([x[0] for x in R[-3:]]); tab[a, k] = (first, last, mean([x[0] for x in R[-2:]])); G.append(sub(last, first)); print(f'  {a:7s} kind {k}: first three {f(first)} | last three {f(last)} | rise {f(G[-1])} | home 1-8 {f(home(t)[0])} never seen {f(new(t)[0])}')
    if len(G) == 4: print(f'  {a:7s} MEAN OF KINDS: first {f(mean([tab[a, k][0] for k in range(4)]))} | last {f(mean([tab[a, k][1] for k in range(4)]))} | RISE {f(mean(G))}')
O = []
for k in range(4):
    t = r(f'c_k{k}_others')
    if t and ('main', k) in tab: R = rooms(t); x = mean([q[0] for q in R[-2:]]); O.append(sub(tab['main', k][2], x)); print(f'  other kinds first, kind {k}: the last two rooms {f(x)} | main, same rooms {f(tab["main", k][2])} | lead of main {f(O[-1])}')
if len(O) == 4: print(f'  LEAD OVER OTHER KINDS FIRST, mean of kinds {f(mean(O))}')
for a in ('nonight', 'dice', 'mute'):
    if all((a, k) in tab for k in range(4)): print(f'  LEAD OVER {a}, last three rooms, mean of kinds {f(mean([sub(tab["main", k][1], tab[a, k][1]) for k in range(4)]))}')
