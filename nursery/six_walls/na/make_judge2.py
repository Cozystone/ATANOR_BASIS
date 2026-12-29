"""judge_s1.py -> judge_s2.py (12-30 06:40, seat na): the same judge, for the second attempt.  Only these differ: the two kinds are called X and Y (drawn.txt knows their names); every score is 'if it had to take one' (two_counts.py, knows), read after the run from the brains that were kept; the old rooms must hold in both counts; a kind in which the copies starved is broken, not a verdict"""
s = open('judge_s1.py', encoding='utf-8').read(); a, b = s.index('import sys, os, json, torch;'), s.index("if HOW == 'judge':"); core = s[a:b]
for x, y in (("'zl'", "'XY'"), ("'lz'", "'YX'"), ("'-z'", "'-X'"), ("'-l'", "'-Y'"), ("'zl/'", "'XY/'"), ("'lz/'", "'YX/'"), ("'-z/'", "'-X/'"), ("'-l/'", "'-Y/'"), ("'one z'", "'one X'"), ("'one l'", "'one Y'"), ("'z'", "'X'"), ("'l'", "'Y'"), ('"z"', '"X"'), ('"l"', '"Y"'), ('z does not stand, so l is not looked at for a pass', 'X does not stand, so Y is not looked at for a pass')): core = core.replace(x, y)
def R(x, y, k=1):
    global core; assert core.count(x) == k, (core.count(x), x[:90]); core = core.replace(x, y)
R("""both = who['XY'] + who['YX']; L = torch.stack([last['birth'][c] - last['end'][c][both] for c in CH]); fine = int((L.max(0).values <= .15).sum()); old = bool(L.mean() <= .03 and fine >= 14); w_ = L.max(0); say(f'  old rooms""", """both = who['XY'] + who['YX']; old = True
    for cnt, sfx in (('had to take one', ''), ('by the hand', ' hand')):
        L = torch.stack([last['birth' + sfx][c] - last['end' + sfx][c][both] for c in CH]); fine = int((L.max(0).values <= .15).sum()); held = bool(L.mean() <= .03 and fine >= 14); old = old and held; w_ = L.max(0); say(f'  {cnt}: old rooms""")
R("""{"kept" if old else "NOT kept"}')""", """{"kept" if held else "NOT kept"}')""")
R("return X, {'birth': B, 'half': X[64], 'end': end,", "return X, {'birth': B, 'half': X[64], 'end': end, 'birth hand': B, 'end hand': end,")
HEAD = '''"""The judge of the second strict run (12-30 06:40, seat na), made from judge_s1.py by make_judge2.py before the body was frozen and before the rooms were drawn.  The line: core/next/papers/table/4_second_line.md.
   python ../na_check/judge_s2.py test          made-up curves
   python ../na_check/judge_s2.py read TAG      from nursery, on the card, only when night/strict/TAG.txt has ended: every kept brain, sheet 610003, 1000 lives a room; then the last sheet 610004, 2000 lives, once
   python ../na_check/judge_s2.py judge TAG
   The two kinds are printed as X and Y.  All scores: right if it had to take one.  Beside, never judged: what the hand did, how often it rested"""
'''
TAIL = '''
TAG = sys.argv[2] if len(sys.argv) > 2 else 's2'; NAMES = lambda: json.loads(__import__('base64').b64decode(open(f'{HERE}/drawn.txt').read()[::-1]))['kinds']; ARMS_ = lambda: open(f'{S}/{TAG}_frozen.txt', encoding='utf-8').read().split('\\n')[1]      # XY/..;YX/..;-X/..;-Y/..
def starved():      # belly empty while living, from the run's own words: part -> 24 numbers
    import re; out = {}
    for l in open(f'{S}/{TAG}.txt', encoding='utf-8', errors='ignore'):
        m = re.search(r' part (\\d+) \\|.*belly empty ([\\d. ]+)', l)
        if m: out[int(m[1])] = [float(x) for x in m[2].split()]
    return out
if HOW == 'judge':
    who = arms(ARMS_()); X = torch.load(f'{HERE}/{TAG}_points.pt'); last = torch.load(f'{HERE}/{TAG}_last.pt'); out = judge(X, last, who); low = starved(); g1 = dict(X=who['XY'], Y=who['YX'])
    for k, a, b in (('X', who['XY'], who['YX']), ('Y', who['YX'], who['XY'])): v = [low[p][i] for p in low for i in (a if p <= 64 else b)]; m = sum(v) / max(len(v), 1); out[f'belly {k}'] = m; print(f'  belly empty while living {k}: {m:.2f}' + ('   BROKEN: they starved; this is no verdict about learning' if m > 1 / 3 else ''))
    print('beside (never judged), the eight that met it first, after two days | the hand right, rests, rests when hungry: ' + ' | '.join(f"{k} birth {float(last['birth hand'][k]):.2f} -> {float(last['half hand'][k][g1[k]].mean()):.2f}, rests {float(last['half rests'][k][g1[k]].mean()):.2f}, {float(last['half hungry'][k][g1[k]].mean()):.2f}" for k in 'XY')); json.dump(out, open(f'{HERE}/{TAG}_verdict.json', 'w'), indent=1)
if HOW == 'read':
    assert f'END {TAG}' in open(f'{S}/{TAG}.txt', encoding='utf-8', errors='ignore').read()[-400:], 'the run has not ended: the sheets stay shut'; assert not os.path.exists(f'{HERE}/{TAG}_last.pt'), 'read once already'; os.environ['FOOD'] = '1'
    sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/strict', '../na_check']; sys.argv = ['x', '-']; import two_counts as T2, time, math; E, J, DEV = T2.E, T2.J, T2.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); t0 = time.time(); name = dict(zip('XY', NAMES())); who = arms(ARMS_()); BOTH = who['XY'] + who['YX']
    born = lambda: E.load([BIRTH]); load = lambda p: T2.flat(torch.load(f'{S}/{TAG}/d{p}.pt', map_location='cpu', weights_only=False)); WIPE = [False]; b_ = J.beat; J.beat = lambda p, *a: b_(p, *a[:5], J.fresh(a[5][0].shape[0], a[5][0].shape[1], opts=a[6]), a[6]) if WIPE[0] else b_(p, *a)
    def one(th, rooms, n, sheet, wipe=False, only=None):      # every brain by itself, the same lives for all -> four counts: hand, knows, rests, rests when hungry
        th = th.clone(); th[:, E.OFF['bank.trust'][0]] = math.log(.3); out = {k: torch.full((4, len(th)), float('nan')) for k in rooms}; WIPE[0] = wipe
        for m in (only if only is not None else range(len(th))):
            for k in rooms: out[k][:, m] = T2.count(E.named(th[m:m + 1]), [(name.get(k, k), n)], sheet)[name.get(k, k)][:, 0].cpu()
        WIPE[0] = False; return out
    pts = {0: {k: v[1].expand(24).clone() for k, v in one(born(), 'XY', 1000, 610003).items()}}
    for p in P1 + P2: pts[p] = {k: v[1] for k, v in one(load(p), 'XY', 1000, 610003).items()}; print('point', p, 'read, %.0f s' % (time.time() - t0), flush=True)
    torch.save(pts, f'{HERE}/{TAG}_points.pt'); last = {}
    def put(nm, d):
        for j, sfx in ((1, ''), (0, ' hand'), (2, ' rests'), (3, ' hungry')): last.setdefault(nm + sfx, {}).update({k: (v[j, 0] if nm.endswith('birth') else v[j]) for k, v in d.items()})
    B, H, D = born(), load(64), load(128); put('birth', one(B, 'XY', 2000, 610004)); put('wiped birth', one(B, 'XY', 2000, 610004, True)); put('half', one(H, 'XY', 2000, 610004, only=BOTH)); put('wiped half', one(H, 'XY', 2000, 610004, True, BOTH)); put('end', one(D, 'XY', 2000, 610004)); print('new kinds read, %.0f s' % (time.time() - t0), flush=True)
    for i in range(0, 16, 4): r = CH[i:i + 4]; put('birth', one(B, r, 2000, 610004)); put('end', one(D, r, 2000, 610004, only=BOTH)); print('old rooms', r, 'read, %.0f s' % (time.time() - t0), flush=True)
    torch.save(last, f'{HERE}/{TAG}_last.pt'); print('kept; now: judge')
'''
open('judge_s2.py', 'w', encoding='utf-8').write(HEAD + core + TAIL); print('written')
