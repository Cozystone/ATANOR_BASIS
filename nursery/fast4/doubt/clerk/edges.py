"""every published line, value exactly on it, a hair above, a hair below: does verdict.py say what section 11 says?   Each case is one made-up infant; all others of its readings pass comfortably."""
import copy
from synth import *
cases = []      # (name, being, expected 'pass' / 'miss', which key should be missed)
def add(name, exp, key, **k): cases.append((name, being(**k), exp, key))
def held(k, r, w=.20): h = copy.deepcopy(GOOD['held']); h[k] = (r, w); return h
def alone(k, r, w=.10): h = copy.deepcopy(GOOD['alone']); h[k] = (r, w); return h
def paces(k, v): h = copy.deepcopy(GOOD['paces']); h[k] = v; return h
L1 = dict(A=.883, D=.754, G=.65, K=.75, N=.84, P=.6175, R=.841); L2 = dict(A=.594, D=.562, G=.278, K=.503, N=.559, P=.617, R=.881)
# line 1: 'at least'; the slow judge prints three decimals
for k, l in L1.items():
    for d in (-.001, 0., .001): v = round(l + d, 4); add(f'1 {k} true {v}', 'pass' if v >= l - 1e-12 else 'miss', f'1 {k}', held=held(k, v))
add('1 P true .6170 (prints .617)', 'miss', '1 P', held=held('P', .6170)); add('1 P true .6174 (prints .617)', 'miss', '1 P', held=held('P', .6174)); add('1 P true .6176 (prints .618)', 'pass', '1 P', held=held('P', .6176)); add('1 A true .8826 (prints .883)', 'miss', '1 A', held=held('A', .8826)); add('1 R true .8405 (prints .841 or .840)', 'miss', '1 R', held=held('R', .84051))
# room H and the wiped twin: .15 above
for r, w in ((.90, .75), (.88, .73), (.85, .70), (.80, .65), (.77, .62), (.75, .60), (.70, .55), (.65, .50), (.60, .45), (.55, .40), (.50, .35), (.48, .33), (.47, .32), (.46, .31), (.45, .30)): add(f'1 H right {r} twin {w}: exactly .15 above', 'pass', '1 H', held=held('H', r, w)); add(f'1 H right {r - .001:.3f} twin {w}: .149 above', 'miss', '1 H', held=held('H', r - .001, w)); add(f'1 H right {r + .001:.3f} twin {w}: .151 above', 'pass', '1 H', held=held('H', r + .001, w))
add('1 H right .478 twin .3349 (prints .33): .1431 above', 'miss', '1 H', held=held('H', .478, .3349)); add('1 H right .481 twin .3349 (prints .33): .1461 above', 'miss', '1 H', held=held('H', .481, .3349)); add('1 H right .484 twin .3251 (prints .33): .1589 above', 'pass', '1 H', held=held('H', .484, .3251)); add('1 H right .479 twin .3251 (prints .33): .1539 above', 'pass', '1 H', held=held('H', .479, .3251))
# N
for v, e in ((.825, 'pass'), (.8249999, 'miss'), (.8250001, 'pass')): add(f'1 N unasked counted {v}', e, '1 N, unasked counted', Nmark=v)
for v, e in ((7., 'pass'), (6.99999, 'miss'), (7.00001, 'pass')): add(f'1 N questions {v}', e, '1 N, questions a life', Nasked=v)
# line 2
for k, l in L2.items():
    for d in (-.00001, 0., .00001):
        v = round(l + d, 5); add(f'2 {k} {v}', 'pass' if v >= l - 1e-12 else 'miss', f'2 {k}', **(dict(alone=alone(k, v)) if k != 'N' else dict(Nall=(v, .01))))
for r, w in ((.90, .75), (.80, .65), (.75, .60), (.60, .45), (.5, .35), (.47, .32)): add(f'2 H right {r} twin {w}: exactly .15', 'pass', '2 H', alone=alone('H', r, w)); add(f'2 H right {r - .00001:.5f} twin {w}', 'miss', '2 H', alone=alone('H', r - .00001, w))
# line 3: worst pace, a fall of more than .05 fails
for k in 'ADGHKPR':
    for a in (.95, .90, .85, .84, .80, .75, .72, .70, .68, .66, .65, .63, .60, .55): add(f'3 {k} {a} falls .050', 'pass', f'3 {k}', paces=paces(k, [a, a, a - .05, a])); add(f'3 {k} {a} falls .051', 'miss', f'3 {k}', paces=paces(k, [a, a, a - .051, a])); add(f'3 {k} {a} falls .049', 'pass', f'3 {k}', paces=paces(k, [a, a, a - .049, a]))
add('3 H true .7004 to .6496 (falls .0508, prints .700 .650)', 'miss', '3 H', paces=paces('H', [.7004, .7004, .6496, .7004])); add('3 H true .6996 to .6503 (falls .0493)', 'pass', '3 H', paces=paces('H', [.6996, .69, .6503, .69]))
for j in range(4): v = [.0, .045, .068, .051]; v[j] = .12; add(f'3 N clock .120 at pace {j}', 'pass', '3 N clock', clock=(v, GOOD['clock'][1])); v = list(v); v[j] = .121; add(f'3 N clock .121 at pace {j}', 'miss', '3 N clock', clock=(v, GOOD['clock'][1])); v = list(v); v[j] = .1204; add(f'3 N clock true .1204 at pace {j} (prints .120)', 'miss', '3 N clock', clock=(v, GOOD['clock'][1]))
for j in range(4): w = [.8, .8, .9, .85]; w[j] = .12; add(f'3 N clock wiped .120 at pace {j}', 'miss', '3 N clock', clock=(GOOD['clock'][0], w)); w = list(w); w[j] = .121; add(f'3 N clock wiped .121 at pace {j}', 'pass', '3 N clock', clock=(GOOD['clock'][0], w))
# second tier: more than
for key, l in dict(Kstrict=.50, K2=.65, R4=.65, LED6=.60, LED8=.55, D3=.65, F=.80, H2=.55, Pnear=.48).items():
    n = dict(Kstrict='Ks', LED6='L6', LED8='L8', Pnear='Pn').get(key, key)
    for v, e in ((l, 'miss'), (l + 1e-6, 'pass'), (l - 1e-6, 'miss')): add(f'4 {n} {v}', e, f'4 {n}', **{key: v})
for v, q, e in ((.84, 7., 'pass'), (.8399999, 7., 'miss'), (.84, 6.9999, 'miss'), (.95, 6.9999, 'miss'), (.84, 7.0001, 'pass')): add(f'4 N1 {v} with {q} questions', e, '4 N1', N1=v, Nasks=q)
nums = {str(20001 + i): c for i, c in enumerate(cases)}
d1 = write(HERE / 'syn/edge_a', {b: c[1] for b, c in nums.items()}); d2 = write(HERE / 'syn/edge_b', {b: c[1] for b, c in nums.items()}, u=8000, sheet=5522); rc, out, err = judge(d1, d2); assert rc == 0, err
S = says(out); assert len(S) == len(cases), (len(S), len(cases)); wrong = []
for b, (name, _, exp, key) in nums.items():
    v, missed = S[b]; missed = missed.replace(' | READINGS MISSING', '§').split('§')[0].strip(); got = 'pass' if v == 'both tiers' else 'miss'; clean = missed in ('nothing', key)
    if got != exp or not clean: wrong.append((name, exp, got, missed))
print(len(cases), 'cases,', len(wrong), 'not as published'); [print('  ', *w, sep=' | ') for w in wrong]
