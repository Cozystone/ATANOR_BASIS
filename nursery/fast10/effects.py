"""Main effects of a balanced trial.  python fast/effects.py RUN [U ..]     reads trial/RUN.json; for every two-valued setting: mean gap of the births that had it minus those that had not, with a standard error from the additive fit's leftovers"""
import json, sys, numpy as np
run, us = sys.argv[1], [int(x) for x in sys.argv[2:]]; J = json.load(open(f'trial/{run}.json')); R = 'ADGHKNPR'; us = us or [J[0]['H'][-1]['u']]
S = {}
for k in ('hands', 'after', 'gain', 'own', 'G', 'U', 'fed', 'focus', 'cool', 'gam', 'lr', 'rooms', 'hungerD', 'care', 'sharp'):
    v = [(int(j['gifts']) & 1) if k == 'hands' else (int(j['gifts']) >> 1 & 1) if k == 'after' else (int(j['gifts']) >> 2 & 1) if k == 'gain' else j.get(k, 0) for j in J]; w = sorted(set(map(str, v)))
    if len(w) == 2: S[k] = np.array([1. if str(x) == w[1] else -1. for x in v]); print(k, ':', w[1] or '-', 'against', w[0] or '-')
X = np.stack([np.ones(len(J))] + list(S.values()), 1)
for u in us:
    Y = np.array([[next(h for h in j['H'] if h['u'] == u)[r][0] for r in R] + [np.nan] * 0 for j in J]); G = np.array([[next(h for h in j['H'] if h['u'] == u)[r][2] for r in R] for j in J]); mis = np.array([next(h for h in j['H'] if h['u'] == u)['G'][4] for j in J]); Z = np.concatenate([Y, mis[:, None], (G >= .15).sum(1, keepdims=True), np.minimum(G, .3).mean(1, keepdims=True)], 1); b, *_ = np.linalg.lstsq(X, Z, rcond=None); res = Z - X @ b; se = np.sqrt((res ** 2).sum(0) / (len(J) - X.shape[1]) / len(J)) * 2
    print(f'\nupdate {u}   ' + ' '.join(f'{r:>12s}' for r in [*R, 'G misled', 'rooms open', 'mean gap'])); print('mean        ' + ' '.join(f'{x:12.3f}' for x in b[0]))
    for i, k in enumerate(S): print(f'{k:11s} ' + ' '.join(f'{2 * b[i + 1, q]:+7.3f}~{se[q]:.3f}'[:13].rjust(12) for q in range(Z.shape[1])))
print(); [print(j['tag'], j['seed'], 'gifts', int(j['gifts']), 'own', int(j['own']), 'G', int(j['G']), 'focus', j['focus'] or '-', '|', ' '.join(f"{r} {j['H'][-1][r][0]:.2f}{'' if j['H'][-1][r][2] >= .15 else '*'}" for r in R), '| misled', j['H'][-1]['G'][4], '| open', sum(j['H'][-1][r][2] >= .15 for r in R)) for j in J]
