"""(seat 기억) read_join.py RUN: the five lines of join1.sh for every form and birth, from RUN.txt, the two counts and the calls.  Nothing is decided here; it only lays the numbers side by side."""
import re, sys, os; S = 'WORK/'; RUN = sys.argv[1]; t = open(S + f'nursery/night/live/{RUN}.txt', encoding='utf-8', errors='replace').read().split('\n'); nums = lambda s: [float(x) for x in re.findall(r'-?\d+\.\d+', s)]
evs, ex, cur = [], [], None
for i, x in enumerate(t):
    m = re.search(rf'{RUN} part (\d+) ', x)
    if m: cur = dict(part=int(m.group(1)), head=x, rows=[]); ex.append(cur); continue
    if cur is not None and re.match(r'   \S+/\S+/\S+/', x): cur['rows'].append(x); continue
    if 'at home with an empty mind' in x: a = x.split('touches on what hurts here ')[1]; here, rest = a.split(' | on what hurts')[0], a.split('rests ')[1]; other = a.split("next one's ")[1].split(' (lot')[0]; evs.append((x.split('mind, ')[1].split(':')[0], nums(here), nums(other), nums(rest)))
arms = [r.split()[0] for r in ex[0]['rows']]; M = len(arms); F = {}; [F.setdefault(a, []).append(m) for m, a in enumerate(arms)]; B = [4283, 4284, 4285, 4286]; birth = [B[m * len(B) // M] for m in range(M)]; f = lambda v: ' '.join('%.2f' % x for x in v)
for a, ms in F.items():
    print('\n==', a, '| births', [birth[m] for m in ms])
    for e in ex: print('  part', e['part'], 'childhood', ' '.join((re.search(r'\(([+-][\d.]+)\)', e['rows'][m]) or [0, '-'])[1] for m in ms), '| worst room', ' '.join((re.search(r'worst (\S+)', e['rows'][m]) or [0, '-'])[1] for m in ms), '|', '  '.join(e['rows'][m].split('|')[-1].strip() for m in ms))
    for w, h, o, r in evs: print(f'  home, {w:16s} hurts here {f([h[m] for m in ms])} | the next one\'s {f([o[m] for m in ms])} | rests {f([r[m] for m in ms])}')
c = S + f'memory_seat/kt/{RUN}_counts.txt'
if os.path.exists(c):
    print('\ntwo counts: right/knows(rests, rests when hungry)')
    for x in open(c, encoding='utf-8', errors='replace'): x = x.rstrip(); m = re.search(r'copy (\d+) ', x); print('  ', (f'{birth[int(m.group(1))]} {arms[int(m.group(1))].split("grow")[-1]:28s}' if m and f'{RUN}/' in x else ''), x)
c = S + f'memory_seat/kt/{RUN}_calls.txt'
if os.path.exists(c): print('\ncalls'); print(open(c, encoding='utf-8', errors='replace').read())
