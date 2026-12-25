"""The second judgement of the stricter gate 3 (its second chance): fast4/verdict_guarded.py with nothing changed but the run file, the tag, the two sheets and how many births there are.  The same thirty-six lines, the same numbers, the same ages, the same first three births of every arm.
Mended on 12-25 before the births (doubters, 17:50): the paper names the nursery whose net read it, and it must be fast9; no verdict while the bell rings (bell.py is run here on both papers); finger-prints of the run file and of every judged snapshot are printed; and beside the published lines stand HIGHER ones, for the rooms in which a better habit without memory was found after the first judgement (floor + .15: D .658, G .532, N .8136 right of those asked and .825 with the unasked counted, R .781).  The word "whole" is kept for a trio that passes the published lines and the higher ones.
   PYTHONUTF8=1 python fast9/verdict_second.py DIR_u7800 DIR_u8000"""
import sys, re, json, os, time, subprocess, hashlib
from pathlib import Path
NUR = Path('D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'); Z_ = os.environ.get; TEST = 'CLERK_TEST_TAG' in os.environ; RUN = NUR / Z_('CLERK_TEST_RUN', 'fast9/runs/gate3w.txt'); TAG = Z_('CLERK_TEST_TAG', 'g3w'); AGES = tuple(tuple(int(y) for y in x.split(':')) for x in Z_('CLERK_TEST_AGES', '7800:5525,8000:5526').split(',')); LIVES = int(Z_('CLERK_TEST_LIVES', 8000));      # the CLERK_TEST_ names are for rehearsals only, and a rehearsal says so
R8 = 'ADGHKNPR'; E = 1e-9
HELD = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); NMARK, NASK = .825, 7.
ALONE = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)
PACE, CLOCK = .05, .12
HIGHER = {'1 D': .808, '1 G': .682, '1 N': .964, '1 N, unasked counted': .975, '1 R': .931}      # decide only whether the word "whole" may be used
TOLD = {'2 A': .608, '2 D': .958, '2 N': .775, '2 P': .652, '2 R': .929}      # nobody holds the belly, floors of habits that were told the exam's own numbers, + .15: printed, decide nothing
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
        if q and q[0] == TAG: g[q[1]] = dict(y.split('=') for y in q[3:])['gifts']
    return g
def arms_of(B):      # an arm = a brain and a childhood: every word of the run file but the number of the birth
    g = {}
    for x in RUN.read_text(encoding='utf-8').splitlines():
        q = x.split('#')[0].split()
        if q and q[0] == TAG: g.setdefault(' '.join(q[2:]), []).append(q[1])
    ks = [dict(y.split('=') for y in k.split()[1:]) for k in g]; differ = [w for w in {w: 1 for k in ks for w in k} if w == 'gifts' or len({k.get(w) for k in ks}) > 1]
    need(sorted(sum(g.values(), [])) == sorted(B), 'the arms do not hold every birth once'); return {' '.join(f'{w}={k.get(w)}' for w in differ): bs for k, bs in zip(ks, g.values())}
def read(d, u, sheet, B):
    """{infant: {line: (value, passed, mark)}} of one age; stops at the first thing that is not whole"""
    d = Path(d); z = {b: {} for b in B}; T = lambda f: (d / f).read_text(encoding='utf-8').splitlines()
    for f in ('rooms.txt', 'lines.json', 'alone.txt', 'paces.txt', 'clock.txt'): need((d / f).exists(), f'{d.name}: {f} is missing')
    def put(nm, k, v, ok, gap, coarse=0.):      # gap: how far above its line (for the marks only)
        m = re.fullmatch(rf'{TAG}_ADGHKNPR_(\d+)_u(\d+)', nm); need(m and m[1] in z, f'{d.name}: unknown infant {nm}'); need(int(m[2]) == u, f'{d.name}: {nm} is not of u{u}'); need(k not in z[m[1]], f'{d.name}: {m[1]} has {k} twice'); z[m[1]][k] = (v, bool(ok), 'R' if abs(gap) <= coarse + E and coarse else '~' if abs(gap) <= 2 * SE.get(k, 0) else '')
    R = T('rooms.txt'); h = re.match(r'# (.*? \d{4}) (?:(fast\w+) )?(\S+) u(\d+) sheet (\d+) lives (\d+) births (.*)', R[0]); need(h, f'{d.name}: no heading'); need(h[2] == 'fast9' or TEST, f'{d.name}: read with the net of {h[2]}, not of fast9'); h = (h[0], h[1], *h.groups()[2:]); need((h[2], int(h[3]), int(h[4]), int(h[5])) == (TAG, u, sheet, LIVES), f'{d.name}: heading says {h[2]} u{h[3]} sheet {h[4]} lives {h[5]}, published are {TAG} u{u} sheet {sheet} lives {LIVES}'); typed = dict(x.split(':') for x in h[6].split()); need(typed == B, f'{d.name}: births or gifts differ from the run file'); need('all done' in R[-1], f'{d.name}: the shell script did not finish')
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
def bell(d):
    """bell.py on one paper; anything but 'the judges agree' stops the verdict"""
    q = subprocess.run([sys.executable, str(NUR / 'fast9/bell.py'), f'trial/{Path(d).name}'], cwd=NUR, capture_output=True, text=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1'}); last = (q.stdout.strip().splitlines() or ['nothing was said'])[-1]
    print(f'bell, {Path(d).name}: {last}'); need(q.returncode == 0 and last == 'the judges agree', f'{Path(d).name}: the bell says "{last}"' + (f' ({q.stderr.strip().splitlines()[-1][:200]})' if q.stderr.strip() else ''))
def prints(B):
    m = lambda f: hashlib.md5(Path(f).read_bytes()).hexdigest()
    print('finger-prints (md5): run file', m(RUN), '| clerk', m(__file__))
    for b in B: print(f'  {b}', *(f"u{u} {m(NUR / f'out/snap/{TAG}_ADGHKNPR_{b}_u{u}.pt')}" for u, _ in AGES))
def verdict(Z, B):
    arms = arms_of(B)
    for g, bs in arms.items():
        print(f'\n## {g}'); print('| line | ' + ' | '.join(bs) + ' |'); print('|---|' + '---|' * len(bs))
        for k in KEYS: print(f'| {k} | ' + ' | '.join(' / '.join('%.3f%s%s' % (z[b][k][0], z[b][k][2], '' if z[b][k][1] else ' **X**') for z in Z) for b in bs) + ' |')
        t1 = {b: all(z[b][k][1] for z in Z for k in KEYS if k[0] in '123') for b in bs}; t2 = {b: t1[b] and all(z[b][k][1] for z in Z for k in KEYS if k[0] == '4') for b in bs}
        for b in bs: print(f'{b}:', 'both tiers' if t2[b] else 'first tier' if t1[b] else 'not', '| missed:', ', '.join(sorted({k for z in Z for k in KEYS if not z[b][k][1]})) or 'nothing', '| digits cannot tell: ' + ', '.join(k for z in Z for k in KEYS if z[b][k][2] == 'R') if any(z[b][k][2] == 'R' for z in Z for k in KEYS) else '')
        over = lambda b, q: sorted({k for z in Z for k, v in q.items() if z[b][k][0] < v - E})
        for b in bs: print(f'{b}: higher lines missed:', ', '.join(over(b, HIGHER)) or 'none', '| beside (told habits, decide nothing):', ', '.join(over(b, TOLD)) or 'none')
        need(len(bs) >= 3, f'arm {g} has {len(bs)} births'); three = bs[:3]; hi = sorted({k for b in three for k in over(b, HIGHER)})
        print(f'**first three of this arm ({" ".join(three)}):', 'NOT PASSED**' if not all(t1[b] for b in three) else 'lives in eight rooms, by a trick where named**' if not all(t2[b] for b in three) else 'GATE 3 WHOLE**' if not hi else f'GATE 3 PASSED BY THE PUBLISHED LINES; higher lines missed: {", ".join(hi)}**')
if __name__ == '__main__':
    if TEST: print('A REHEARSAL, NOT A JUDGEMENT:', TAG, RUN.name, AGES, LIVES)
    try:
        need(len(sys.argv) == 3, f'{len(sys.argv) - 1} folders given, the two published ages are needed'); B = born(); need(len(B) >= 3, 'the run file holds fewer than three births'); prints(B); [bell(d) for d in sys.argv[1:]]; verdict([read(d, u, s, B) for d, (u, s) in zip(sys.argv[1:], AGES)], B)
    except Stop as e: print('NO VERDICT:', e); sys.exit(2)
