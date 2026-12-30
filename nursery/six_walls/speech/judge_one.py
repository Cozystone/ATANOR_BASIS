"""judge_one.py : lines (S1)..(S6) of the one sheet (lines_life.txt, the eleventh)"""
import json, os, numpy as np; two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9); f = lambda v: ' '.join('%+.3f' % x for x in v); ff = lambda v: ' '.join('%.3f' % x for x in v)
for tag, seed in (('_one', 301), ('_pair', 303)):
    BB = [b for b in ('4286', '4283', '4284', '4285') if os.path.exists(f'klife12_{b}_{seed}{tag}.json')]
    if not BB: continue
    Z = {b: json.load(open(f'klife12_{b}_{seed}{tag}.json')) for b in BB}; W = Z[BB[0]]['ways']; H = len(Z[BB[0]]['bel']); mid = H // 2
    g = lambda b, k, w: np.array(Z[b][k])[mid:, W.index(w)].mean(); d = lambda b, x, w: float(two(np.array(Z[b]['res'])[mid:, x][:, :, W.index(w)].sum((0, 2)))); e = lambda b, x, w: float(np.array(Z[b]['res'])[mid:, x][:, :2, W.index(w)].sum(1).mean()); A = lambda q: np.array([q(b) for b in BB])
    print(f'== {tag[1:]} (dice {seed}) births', BB)
    for w in W: print(f'{w:36s} whole {ff(A(lambda b: g(b, "bel", w)))} | meals {ff(A(lambda b: g(b, "eat", w)))} | fed once {ff(A(lambda b: d(b, 2, w)))} | called {ff(A(lambda b: d(b, 0, w)))} (goes to either {ff(A(lambda b: e(b, 0, w)))}) | not called {ff(A(lambda b: d(b, 1, w)))}')
    T2, S = 'names guess fade half', 'names guess sheet half heed'; D = lambda x, a, c: A(lambda b: d(b, x, a) - d(b, x, c)); L = lambda a, c: A(lambda b: g(b, 'bel', a) - g(b, 'bel', c))
    for S_ in [w for w in ('names guess sheet half', S) if w in W]: print(f'  [{S_}] (S1) door, fed: one less two', f(D(2, S_, T2)), '| (S2) called: one less two', f(D(0, S_, T2)), '| (S3) whole: one less two', f(L(S_, T2)), 'mean %+.3f' % L(S_, T2).mean())
    print('  over the still eye: door one', f(D(2, S, 'names')), 'two', f(D(2, T2, 'names')), '| whole one', f(L(S, 'names')), 'two', f(L(T2, 'names')), 'ceiling', f(L('names true', 'names'))); lo = 'loose guess sheet half heed'; print('  (S5) names over any names: door', f(D(2, S, lo)), '| whole', f(L(S, lo)))
    if S + ' strange' in W: print("  (S6) a stranger's eye less still", f(D(2, S + ' strange', 'names')))
    if S + ' nocall' in W: print('  what understanding a call is worth: whole', f(L(S, S + ' nocall')), '| called', f(D(0, S, S + ' nocall')))
