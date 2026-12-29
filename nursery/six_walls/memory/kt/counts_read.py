"""counts_read.py RUN [COPIES_A_BIRTH]   (seat 기억) from RUN_counts.txt: per birth and form the rise of every kind ('knows': had she to take one), the shared rise of the crossed rooms p r w, k's rise beyond it, and the rise as a share of the room there was (what one who knows all has: k .93 p .84 r 1.00 w .86, na and the lead 12-30 07:25)"""
import sys, re; F = f"WORK/memory_seat/kt/{sys.argv[1]}_counts.txt"; TOP = dict(l=.97, k=.93, p=.84, r=1.0, w=.86); L = open(F, encoding='utf-8').read().splitlines(); rows = []
for x in L:
    m = re.match(r'(\S+) copy (\d+) \| (.*?) \| mean', x)
    if m: rows.append((m[1], int(m[2]), {q[0]: tuple(float(v) for v in q[1:]) for q in re.findall(r'(\S) ([\d.]+)/([\d.]+)\(r([\d.]+),([\d.]+)\)', m[3])}))
born = [r for r in rows if 'snap/' in r[0]]; lived = [r for r in rows if 'snap/' not in r[0]]; B = len(born); n = int(sys.argv[2]) if len(sys.argv) > 2 else -(-len(lived) // B); f = lambda v: '%+.2f' % v
for form in range(n):
    print(f'form {form + 1}')
    out = []
    for b in [b for b in range(B) if b * n + form < len(lived)]:
        z, y = born[b][2], lived[b * n + form][2]; d = {k: y[k][1] - z[k][1] for k in z}; sh = sum(d[k] for k in 'prw') / 3; out.append((d, sh)); print('  ', born[b][0][-9:-5], ' '.join(f'{k} {z[k][1]:.2f}>{y[k][1]:.2f}' for k in z), f'| k {f(d["k"])} = shared {f(sh)} + its own {f(d["k"] - sh)} | of the room there was:', ' '.join(f'{k} {d[k] / max(.01, TOP[k] - z[k][1]):.0%}' for k in z), '| rests', ' '.join(f'{k} {y[k][2]:.2f}' for k in z))
    print('   mean', ' '.join(f'{k} {f(sum(d[k] for d, _ in out) / len(out))}' for k in out[0][0]), '| shared', f(sum(s for _, s in out) / len(out)), "| k's own", f(sum(d['k'] - s for d, s in out) / len(out)))
