"""The lines of the stricter gate 3 (research/E31-small-gates.md, 12-25 10:02) applied to the readings of tmp/hard4.sh, and nothing else.  Written 12-25 10:09, before the first exam of the judged infants, and tried on those of tlook13; every number below stands in the record.
   PYTHONUTF8=1 python fast4/verdict.py DIR [DIR ..]      DIR: trial/hard4_TAG_uU_SHEET.  An infant passes if it passes in every DIR given (the last two exam ages); an arm if its first three births do."""
import sys, re, json, math
from pathlib import Path
R8 = 'ADGHKNPR'
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); NMARK, NASK = .825, 7.      # 1: one look a second, somebody holds the belly; and .15 above the wiped twin (room H: above the silent and the swapped word)
ALONE = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)                            # 2: nobody holds the belly, the starved count as wrong; and .15 above the wiped twin
PACE, CLOCK = .05, .12                                                                         # 3: the worst pace against its own one look a second; the timing ruler of room N at every pace, and wiped above it
TIER2 = dict(Ks=.50, K2=.65, R4=.65, L6=.60, L8=.55, D3=.65, F=.80, H2=.55, N1=.84, Pn=.48)     # 4-11


def read(d):
    """{infant: {line: (value, passed)}} of one age"""
    d = Path(d); z = {}
    def put(b, k, v, ok): z.setdefault(b, {})[k] = (v, bool(ok))
    for x in (d / 'rooms.txt').read_text(encoding='utf-8', errors='replace').splitlines():       # the slow judge
        m = re.match(r'\S+_(\d+)_u\d+ \|', x)
        if m:
            for k, v, w in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x): v, w = float(v), float(w); put(m[1], f'1 {k}', v, v >= HELD.get(k, 0) and v - w >= .15)
    for r in json.load(open(d / 'lines.json')):
        b = r['file'].split('_')[-2]; put(b, '1 N, unasked counted', r['Nmark'], r['Nmark'] >= NMARK); q = r.get('Nasked', r['Nasks']); put(b, '1 N, questions a life', q, q >= NASK)
        t = dict(Ks=r['Kstrict'], K2=r['K2'], R4=r['R4'], L6=r['LED6'], L8=r['LED8'], D3=r['D1'][1], F=r['D1'][2], H2=r['H2'], N1=r['N1'], Pn=r['Pnear'])
        for k, v in t.items(): put(b, f'4 {k}', v, (v >= TIER2[k] and r['Nasks'] >= NASK) if k == 'N1' else v > TIER2[k])
    for x in (d / 'alone.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        if x.startswith('JSON {'):
            r = json.loads(x[5:]); b = re.search(r'_(\d+)_u\d+', r['file'])[1]; r = r['rooms']
            for k in R8: q = r['Nall'] if k == 'N' else r[k]; put(b, f'2 {k}', q['right'], q['right'] >= ALONE.get(k, 0) and q['right'] - q['wiped'] >= .15)
    for x in (d / 'paces.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        m = re.match(r'\S+_(\d+)_u\d+ ', x)
        if m:
            for k, v in re.findall(r'\| ([A-Z]) ([\d.X/]+)', x):
                v = [float(y.rstrip('X')) for y in v.split('/')]
                if k != 'N': put(m[1], f'3 {k}', min(v[1:]) - v[0], min(v[1:]) - v[0] >= -PACE)
    for x in (d / 'clock.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        m = re.match(r'\S+_(\d+)_u\d+ \d+ ([\d./]+) \| ([\d./]+)', x)
        if m: v, w = [[float(y) for y in q.split('/')] for q in (m[2], m[3])]; put(m[1], '3 N clock', max(v), max(v) <= CLOCK and min(w) > CLOCK)
    return z


def arms(d):
    m = re.search(r'births (.*)', (Path(d) / 'rooms.txt').read_text(encoding='utf-8', errors='replace').splitlines()[0])[1].split(); g = {}
    for x in m: g.setdefault(x.split(':')[1], []).append(x.split(':')[0])
    return g


if __name__ == '__main__':
    D = sys.argv[1:]; Z = [read(d) for d in D]; G = arms(D[0]); order = sorted({k for z in Z for v in z.values() for k in v}, key=lambda k: (k[0], R8.index(k[2]) if k[2] in R8 and (len(k) == 3 or k[3] in ' ,') else 9))
    want = 8 + 2 + 8 + 8 + 10
    for g, bs in G.items():
        print(f'\n## gifts {g}'); print('| line | ' + ' | '.join(bs) + ' |'); print('|---|' + '---|' * len(bs))
        for k in order: print(f'| {k} | ' + ' | '.join(' / '.join((('%.3f' % z[b][k][0]) + ('' if z[b][k][1] else ' **X**')) if k in z.get(b, {}) else '?' for z in Z) for b in bs) + ' |')
        t1 = {b: all(len([k for k in z.get(b, {})]) == want for z in Z) and all(v[1] for z in Z for k, v in z[b].items() if k[0] in '123') for b in bs}; t2 = {b: all(v[1] for z in Z for k, v in z.get(b, {}).items() if k[0] == '4') and t1[b] for b in bs}
        miss = {b: sorted({k for z in Z for k, v in z.get(b, {}).items() if not v[1]}) for b in bs}
        for b in bs: print(f'{b}:', 'both tiers' if t2[b] else 'first tier' if t1[b] else 'not', '| missed:', ', '.join(miss[b]) or 'nothing', '' if all(len(z.get(b, {})) == want for z in Z) else f'| READINGS MISSING {[len(z.get(b, {})) for z in Z]} of {want}')
        three = bs[:3]; print('**first three of this arm:', 'GATE 3 WHOLE**' if all(t2[b] for b in three) else 'lives in eight rooms, by a trick where named**' if all(t1[b] for b in three) else 'NOT PASSED**')
