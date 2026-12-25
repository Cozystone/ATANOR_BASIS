"""section 10's rule for the value of a part (dropped unless the eight without it are more than .03 worse in some room): how often does it 'keep' a part that does nothing?  Sixteen older grown infants of ONE recipe, split at random into eight and eight.   And the line of room A alone, for infants like those sixteen."""
import re, json, math, itertools, random
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery/'; random.seed(1); ph = lambda x: .5 * (1 + math.erf(x / 2 ** .5))
for age in ('u1900', 'u2000'):
    R = {}
    for f in (f'judge_g3b_{age}', f'judge_g3b_rest_{age}'):
        for x in open(NUR + f'trial/{f}.txt', encoding='utf-8', errors='replace'):
            m = re.match(r'g3b_\w+_(\d+)_u\d+ \|', x)
            if m:
                for k, v in re.findall(r'\| ([A-Z]) ([\d.]+)/', x): R.setdefault(m[1], {})[k] = float(v)
    ids = sorted(R); ks = sorted(set.intersection(*[set(v) for v in R.values()])); sd = {k: (lambda w: (sum((x - sum(w) / len(w)) ** 2 for x in w) / (len(w) - 1)) ** .5)([R[i][k] for i in ids]) for k in ks}; kept = tot = 0; by = {k: 0 for k in ks}
    for c in itertools.combinations(ids, 8):
        w = set(c); tot += 1; bad = [k for k in ks if sum(R[i][k] for i in ids if i not in w) / 8 - sum(R[i][k] for i in w) / 8 > .03]; kept += bool(bad)
        for k in bad: by[k] += 1
    print(age, len(ids), 'infants, rooms', ''.join(ks), '| spread between infants', {k: round(v, 3) for k, v in sd.items()}, f'| a part that does nothing is kept in {kept / tot:.3f} of {tot} splits', {k: round(v / tot, 3) for k, v in by.items() if v})
A = {}
for f in ('six', 'ten'):
    for x in open(NUR + f'tmp/g3alone/out/{f}.txt', encoding='utf-8', errors='replace'):
        if x.startswith('JSON {'): r = json.loads(x[5:]); b = re.search(r'_(\d+)_u(\d+)', r['file']); A.setdefault(b[1], []).append(r['rooms']['A']['right'])
m = {b: sum(v) / len(v) for b, v in A.items()}; s = .0053; p = {b: ph((v - .594) / s) ** 2 for b, v in m.items()}; q = [math.prod(p[i] for i in c) for c in itertools.combinations(p, 3)]
print('room A alone, line .594: means of two ages', ' '.join(f'{v:.3f}' for v in sorted(m.values())), f'| passes both ages: {sum(p.values()) / len(p):.2f} of such infants, {sum(q) / len(q):.2f} of such trios; passed in fact at both ages:', sum(all(x >= .594 for x in v) for v in A.values()), 'of', len(A), '; at exactly one of the two:', sum(sum(x >= .594 for x in v) == 1 for v in A.values()))
# a trio that truly clears every line, by .01 or by .02 on the noisiest ones
SE = {'1 A': .0025, '1 G': .0058, '2 A': .0053, '2 G': .0048, '2 K': .0048, '2 N': .0043, '3 G': .0059, '4 Ks': .0039, '4 R4': .0069, '4 L8': .0039, '4 D3': .0053, '4 F': .008, '4 H2': .0038}
for d in (.005, .01, .02): print(f'true value {d} above the line: chance of a trio to be passed at both ages on that line', {k: round(ph(d / v) ** 6, 2) for k, v in SE.items()})
