"""Written by the clerk among the doubters (12-25, before any score) and adopted at 12:3x: fast4/verdict.py with its gaps closed.  The same thirty-six lines, the same numbers, the same two names for a pass.  What is new:
   it gives NO VERDICT unless there are exactly the two published ages on the two published sheets with the published lives, the sixteen births with their gifts as in fast4/runs/gate3u.txt, and every file whole (every infant once, four paces, four and four clock numbers, Nasked, alone.txt with the same dice and lives);
   the first three of an arm are taken from the run file, not from the order typed on a command line;
   a difference is compared with a tolerance of 1e-9, so that exactly .15 above and exactly .050 below count as published;
   a cell whose printed digits cannot tell on which side of the line it lies is marked R (read it again with more digits; the dice are fixed, so the number is the same), a cell within two chance errors of its line is marked ~.
   PYTHONUTF8=1 python verdict_guarded.py DIR_u7800 DIR_u8000"""
import sys, re, json, os, time
from pathlib import Path
NUR = Path('D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); RUN = NUR / 'fast4/runs/gate3u.txt'; TAG = os.environ.get('CLERK_TEST_TAG', 'g3u'); AGES = ((7800, 5521), (8000, 5522)); LIVES = 8000; R8 = 'ADGHKNPR'; E = 1e-9
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); NMARK, NASK = .825, 7.
ALONE = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)
PACE, CLOCK = .05, .12
TIER2 = dict(Ks=.50, K2=.65, R4=.65, L6=.60, L8=.55, D3=.65, F=.80, H2=.55, N1=.84, Pn=.48)
SE = {'1 A': .0025, '1 D': .0019, '1 G': .0058, '1 K': .0014, '1 N': .0021, '1 P': .0019, '1 R': .001, '1 N, unasked counted': .0024, '1 N, questions a life': .03, '2 A': .0053, '2 D': .0038, '2 G': .0048, '2 K': .0048, '2 N': .0043, '2 P': .003, '2 R': .0016, '3 A': .0026, '3 D': .0022, '3 G': .0059, '3 H': .0017, '3 K': .0024, '3 P': .0033, '3 R': .0022, '4 Ks': .0039, '4 K2': .0018, '4 R4': .0069, '4 L6': .0031, '4 L8': .0039, '4 D3': .0053, '4 F': .008, '4 H2': .0038, '4 N1': .0011, '4 Pn': .0032}      # measured on grown practice infants, tmp/g3doubt/clerk/luck.py
KEYS = [f'1 {k}' for k in R8] + ['1 N, unasked counted', '1 N, questions a life'] + [f'2 {k}' for k in R8] + [f'3 {k}' for k in R8 if k != 'N'] + ['3 N clock'] + [f'4 {k}' for k in TIER2]; assert len(KEYS) == 36
class Stop(Exception): pass
def need(ok, why):
    if not ok: raise Stop(why)
def born():      # the published births, in the order in which they are published
    g = {}
    for x in RUN.read_text(encoding='utf-8').splitlines():
        q = x.split('#')[0].split()
        if q and q[0] == 'g3u': g[q[1]] = dict(y.split('=') for y in q[3:])['gifts']
    return g
def read(d, u, sheet, B):
    """{infant: {line: (value, passed, mark)}} of one age; stops at the first thing that is not whole"""
    d = Path(d); z = {b: {} for b in B}; T = lambda f: (d / f).read_text(encoding='utf-8').splitlines()
    for f in ('rooms.txt', 'lines.json', 'alone.txt', 'paces.txt', 'clock.txt'): need((d / f).exists(), f'{d.name}: {f} is missing')
    def put(nm, k, v, ok, gap, coarse=0.):      # gap: how far above its line (for the marks only)
        m = re.fullmatch(rf'{TAG}_ADGHKNPR_(\d+)_u(\d+)', nm); need(m and m[1] in z, f'{d.name}: unknown infant {nm}'); need(int(m[2]) == u, f'{d.name}: {nm} is not of u{u}'); need(k not in z[m[1]], f'{d.name}: {m[1]} has {k} twice'); z[m[1]][k] = (v, bool(ok), 'R' if abs(gap) <= coarse + E and coarse else '~' if abs(gap) <= 2 * SE.get(k, 0) else '')
    R = T('rooms.txt'); h = re.match(r'# (.*?) (\S+) u(\d+) sheet (\d+) lives (\d+) births (.*)', R[0]); need(h, f'{d.name}: no heading'); need((h[2], int(h[3]), int(h[4]), int(h[5])) == (TAG, u, sheet, LIVES), f'{d.name}: heading says {h[2]} u{h[3]} sheet {h[4]} lives {h[5]}, published are {TAG} u{u} sheet {sheet} lives {LIVES}'); typed = dict(x.split(':') for x in h[6].split()); need(typed == B, f'{d.name}: births or gifts differ from the run file'); need('all done' in R[-1], f'{d.name}: the shell script did not finish')
    began = time.mktime(time.strptime(' '.join(h[1].split()), '%a %b %d %H:%M:%S %Y'))
    for f in ('lines.json', 'alone.txt', 'paces.txt', 'clock.txt'): need((d / f).stat().st_mtime >= began - 1, f'{d.name}: {f} is older than the reading')
    half = lambda s: .5 * 10. ** -len(s.split('.')[1]) if '.' in s else .5
    for x in R:
        m = re.match(r'(\S+_u\d+) \|', x)
        if m:
            for k, a, b in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x): v, w = float(a), float(b); g1, g2 = v - HELD.get(k, 0), v - w - .15; put(m[1], f'1 {k}', v, g1 >= -E and g2 >= -E, min(g1, g2), half(a) if g1 <= g2 else half(a) + half(b))
    for r in json.load(open(d / 'lines.json')):
        f = r['file']; b = f.split('_')[-2]; need(str(r['gifts']) == B.get(b), f'{d.name}: lines.json has other gifts for {b}'); need('Nasked' in r, f'{d.name}: lines.json has no Nasked for {b}'); put(f, '1 N, unasked counted', r['Nmark'], r['Nmark'] >= NMARK, r['Nmark'] - NMARK); put(f, '1 N, questions a life', r['Nasked'], r['Nasked'] >= NASK, r['Nasked'] - NASK)
        for k, v in dict(Ks=r['Kstrict'], K2=r['K2'], R4=r['R4'], L6=r['LED6'], L8=r['LED8'], D3=r['D1'][1], F=r['D1'][2], H2=r['H2'], N1=r['N1'], Pn=r['Pnear']).items(): put(f, f'4 {k}', v, (v >= TIER2[k] and r['Nasks'] >= NASK) if k == 'N1' else v > TIER2[k], v - TIER2[k])
    for x in T('alone.txt'):
        if x.startswith('JSON {'):
            r = json.loads(x[5:]); f = r['file']; b = f.split('_')[-2]; need((r['n'], r['seed'], str(r['opts'])) == (LIVES, sheet, B.get(b)), f'{d.name}: alone.txt was read with {r["n"]} lives, sheet {r["seed"]}, gifts {r["opts"]} for {b}')
            for k in R8: q = r['rooms']['Nall'] if k == 'N' else r['rooms'][k]; g = min(q['right'] - ALONE.get(k, 0), q['right'] - q['wiped'] - .15); put(f, f'2 {k}', q['right'], g >= -E, g)
    for x in T('paces.txt'):
        m = re.match(r'(\S+_u\d+) \d+ ', x)
        if m:
            for k, v in re.findall(r'\| ([A-Z]) ([\d.X/]+)', x):
                s = [y.rstrip('X') for y in v.split('/')]; need(len(s) == 4 and all(s), f'{d.name}: {m[1]} room {k} has {len(s)} paces'); v = [float(y) for y in s]
                if k != 'N': put(m[1], f'3 {k}', min(v[1:]) - v[0], min(v[1:]) - v[0] >= -PACE - E, min(v[1:]) - v[0] + PACE, 2 * half(s[0]))
    for x in T('clock.txt'):
        m = re.match(r'(\S+_u\d+) \d+ ([\d./]+) \| ([\d./]+)', x)
        if m: a, b = m[2].split('/'), m[3].split('/'); need(len(a) == len(b) == 4 and all(a + b), f'{d.name}: {m[1]} has {len(a)} and {len(b)} clock numbers'); v, w = [float(y) for y in a], [float(y) for y in b]; put(m[1], '3 N clock', max(v), max(v) <= CLOCK + E and min(w) > CLOCK + E, min(CLOCK - max(v), min(w) - CLOCK), half(a[0]))
    for b in z: miss = [k for k in KEYS if k not in z[b]]; need(not miss, f'{d.name}: {b} has no reading for {", ".join(miss)}')
    return z
def verdict(Z, B):
    arms = {}
    for b, g in B.items(): arms.setdefault(g, []).append(b)
    for g, bs in arms.items():
        print(f'\n## gifts {g}'); print('| line | ' + ' | '.join(bs) + ' |'); print('|---|' + '---|' * len(bs))
        for k in KEYS: print(f'| {k} | ' + ' | '.join(' / '.join('%.3f%s%s' % (z[b][k][0], z[b][k][2], '' if z[b][k][1] else ' **X**') for z in Z) for b in bs) + ' |')
        t1 = {b: all(z[b][k][1] for z in Z for k in KEYS if k[0] in '123') for b in bs}; t2 = {b: t1[b] and all(z[b][k][1] for z in Z for k in KEYS if k[0] == '4') for b in bs}
        for b in bs: print(f'{b}:', 'both tiers' if t2[b] else 'first tier' if t1[b] else 'not', '| missed:', ', '.join(sorted({k for z in Z for k in KEYS if not z[b][k][1]})) or 'nothing', '| digits cannot tell: ' + ', '.join(k for z in Z for k in KEYS if z[b][k][2] == 'R') if any(z[b][k][2] == 'R' for z in Z for k in KEYS) else '')
        need(len(bs) >= 3, f'arm {g} has {len(bs)} births'); three = bs[:3]; print(f'**first three of this arm ({" ".join(three)}):', 'GATE 3 WHOLE**' if all(t2[b] for b in three) else 'lives in eight rooms, by a trick where named**' if all(t1[b] for b in three) else 'NOT PASSED**')
if __name__ == '__main__':
    try:
        need(len(sys.argv) == 3, f'{len(sys.argv) - 1} folders given, the two published ages are needed'); B = born(); need(len(B) == 16, 'the run file does not hold sixteen births'); verdict([read(d, u, s, B) for d, (u, s) in zip(sys.argv[1:], AGES)], B)
    except Stop as e: print('NO VERDICT:', e); sys.exit(2)
