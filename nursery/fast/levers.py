"""What each lever of the screening gate3s did to the stricter readings.   PYTHONUTF8=1 python fast/levers.py RUN STRICT_OUT [STRICT_OUT ..] [W=FILE ..]
RUN: trial/RUN.json (settings and the exam curves of the births); STRICT_OUT: what fast/strict.py printed for these births (any number of files, any order, the birth's number is read from the name); W=FILE: 'seed value value' a line (the weighed reading of room G and its four-wrong set).
For every reading: births with the lever minus births without it, with a standard error from what the additive fit leaves over (16 births, 7 levers: 8 left)."""
import json, re, sys
import numpy as np
run, files = sys.argv[1], [x for x in sys.argv[2:] if '=' not in x]; W = {}
for x in sys.argv[2:]:
    if x.startswith('W='):
        for l in open(x[2:], encoding='utf-8'): v = l.split(); W[int(v[0])] = [float(y) for y in v[1:]]
J = json.load(open(f'trial/{run}.json')); num = r'([-+]?\d*\.\d+)'
LEV = dict(gift8=lambda j: int(j['gifts']) >> 3 & 1, lampR=lambda j: float(j['lampR']) > 0, half=lambda j: float(j['half']) > 0, hungerH=lambda j: float(j['hungerH']) > 1, miss=lambda j: float(j['miss']) > 0, lam=lambda j: float(j.get('lam', .95)) < .95, bareK=lambda j: 'K' in str(j['bare']))
LEV = {k: np.array([1. if f(j) else -1. for j in J]) for k, f in LEV.items()}; LEV = {k: v for k, v in LEV.items() if abs(v.sum()) < len(J)}
PAT = {'Kstr': r' K ' + num, 'K>=.4': r'belly>=\.4 ' + num, 'R4': r'R4 ' + num, 'Gmis': r'\| G ' + num, 'G2': r'\| G2 ' + num, 'D3': r'\| D3 ' + num, 'H2': r'\| H2 ' + num, 'H1': r'\| H1 ' + num, 'N1': r'\| N1 ' + num, 'P': r'\| P ' + num, **{'r' + k: rf'right .*\b{k} ' + num for k in 'KRPGDHN'}}
S = {}
for f in files:
    for l in open(f, encoding='utf-8'):
        m = re.match(r'\S+?_(\d{4})_u(\d+)', l)
        if m: S.setdefault(int(m[1]), []).append([float(re.search(p, l)[1]) for p in PAT.values()] + W.get(int(m[1]), []))
names = list(PAT) + (['W', 'W4'] if W else []); Y = np.array([np.mean(S[int(j['seed'])], 0) for j in J]); Y = np.concatenate([Y, Y[:, [names.index('r' + k) for k in 'KRPGDHN']].mean(1, keepdims=True)], 1); names.append('7 rooms'); Y = np.concatenate([Y, np.array([np.mean([h['A'][0] for h in j['H'][-2:]]) for j in J])[:, None]], 1); names.append('rA')      # room A: the mean of the last two fast exams, the strict reader does not visit it

X = np.stack([np.ones(len(J))] + list(LEV.values()), 1); b, *_ = np.linalg.lstsq(X, Y, rcond=None); left = Y - X @ b; df = len(J) - X.shape[1]; se = 2 * np.sqrt((left ** 2).sum(0) / df / len(J))
print(f'{len(J)} births, {df} left for the scatter; difference with minus without (standard error at the foot); * up by more than twice the scatter, ! down by more than three times the scatter and by more than .02\n' + ' ' * 9 + ''.join(f'{n:>8s}' for n in names)); print('mean     ' + ''.join(f'{x:8.3f}' for x in Y.mean(0)))
for i, k in enumerate(LEV): print(f'{k:9s}' + ''.join(f'{2 * b[i + 1, q]:+7.3f}' + ('*' if 2 * b[i + 1, q] > 2 * se[q] else '!' if 2 * b[i + 1, q] < -max(3 * se[q], .02) else ' ') for q in range(len(names))))
print('scatter  ' + ''.join(f'{x:8.3f}' for x in se)); LINE = {'Kstr': .5, 'R4': .65, 'Gmis': .5, 'D3': .55, 'H2': .55, 'N1': .84, 'P': .48, **({'W': .6, 'W4': .6} if W else {})}
print('births over the R4 line, with and without:', ', '.join(f"{k} {int(((Y[:, names.index('R4')] > .65) & (v > 0)).sum())} and {int(((Y[:, names.index('R4')] > .65) & (v < 0)).sum())}" for k, v in LEV.items()))
print('\nbirth ' + ' '.join(f'{k:>7s}' for k in LEV) + ' | ' + ' '.join(f'{k:>6s}' for k in LINE) + ' | over')
for m, j in enumerate(J): v = {k: Y[m, names.index(k)] for k in LINE}; print(f"{int(j['seed'])}  " + ' '.join(f"{'x' if LEV[k][m] > 0 else '-':>7s}" for k in LEV) + ' | ' + ' '.join(f'{v[k]:5.2f}' + (' ' if v[k] > LINE[k] - 1e-9 else '<') for k in LINE) + f' | {sum(v[k] > LINE[k] - 1e-9 for k in LINE)} of {len(LINE)}')
