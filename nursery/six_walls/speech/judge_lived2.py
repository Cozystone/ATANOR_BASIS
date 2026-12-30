import json, os, numpy as np; S = 'WORK/mouth/'; A = 'image noheed worth bything'; b0 = None; T = {}
for k in ['b'] + ['anew1_%d' % x for x in (0, 4, 8, 2, 6, 10)] + ['mixed1_%d' % x for x in (0, 3, 1, 4, 2, 5)] + ['dusk1_%d' % x for x in (0, 4, 1, 5)]:
    f = S + f'half2_4286_208_0_m{k}.json'
    if not os.path.exists(f): print('missing', k); continue
    d = json.load(open(f)); r = np.array(d['res']); m, q = d['ways'].index(A), d['ways'].index('deaf'); bel = [sum(x['belly'][j] for x in d['rows'][3:]) / (3 * d['Q'] * d['N']) for j in (m, q)]; one = (r[4, :, m] + r[4, :, q]) / 2; how = np.array(d['how'], float)      # [hungry][in view][kind][way]
    T[k] = dict(bel=bel, one=one[1:].mean(), told=r[0, 1:4, m].mean(), how=how[..., [m, q]])
h0 = T['b']['how']; print('how shape', h0.shape); f = lambda v: ' '.join('%.2f' % x for x in v); lost = {}
print('name | wholeness: told, deaf (mean, less than as born) | fed her once, there again: | full: rests (food in view, not) | hungry and food there: rests eats other again-an-empty-one | hungry, no food there: rests, other, again')
for k, z in T.items():
    h = z['how'].mean(3) if z['how'].ndim == 4 else z['how']; mb = np.mean(z['bel']); lost[k] = mb - np.mean(T['b']['bel'])
    print(f"{k:9s} | {z['bel'][0]:.3f} {z['bel'][1]:.3f} ({mb:.3f} {lost[k]:+.3f}) | once {z['one']:.3f} told {z['told']:.3f} | full rests {h[0, 1, 0]:.2f} {h[0, 0, 0]:.2f} | hungry, food there: {f(h[1, 1])} | hungry, none there: {f(h[1, 0])}")
print('\nshares'); s = {k: (lambda h: h / h.sum(2, keepdims=True))(z['how'].sum(3)) for k, z in T.items()}; b = s['b']; keys = [k for k in T if k != 'b']
for k in T: h = s[k]; w = T[k]['how'].sum((2, 3)); w = w / w.sum(); print(f"{k:9s} full, food there: rests eats other again {f(h[0, 1])} | full, none there: {f(h[0, 0])} | hungry, food there: {f(h[1, 1])} | hungry, none there: {f(h[1, 0])} | share of looks (full there, full not, hungry there, hungry not) {f([w[0, 1], w[0, 0], w[1, 1], w[1, 0]])}")
ev = [k for k in keys if not k.startswith('anew')]; day = [k for k in keys if k.startswith('anew')]
print('(1) evening:', ' '.join('%+.3f' % lost[k] for k in ev), 'mean %+.3f' % np.mean([lost[k] for k in ev]), '| by day', ' '.join('%+.3f' % lost[k] for k in day), 'mean %+.3f' % np.mean([lost[k] for k in day]))
for a_, n_ in ((('mixed1_0', 'mixed1_3'), 'evening, empty mind'), (('mixed1_1', 'mixed1_4'), 'half'), (('mixed1_2', 'mixed1_5'), 'memory of then'), (('dusk1_0', 'dusk1_4'), 'x10 four times'), (('dusk1_1', 'dusk1_5'), 'x20 four times')): print('     ', n_, '%+.3f' % np.mean([lost[k] for k in a_]))
full = {k: (T[k]['how'].sum(3)[0, :, 0].sum() / T[k]['how'].sum(3)[0].sum()) for k in T}; print('(2) full: rests', '%.2f' % full['b'], '|', ' '.join('%.2f' % full[k] for k in keys), '| .05 or more lower in', sum(full[k] <= full['b'] - .05 for k in keys), 'of', len(keys))
print('(3) hungry, food there: eats', '%.3f' % b[1, 1, 1], '|', ' '.join('%.3f' % s[k][1, 1, 1] for k in keys), '| .05 or more lower in', sum(s[k][1, 1, 1] <= b[1, 1, 1] - .05 for k in keys), '| rests', '%.3f' % b[1, 1, 0], '|', ' '.join('%.3f' % s[k][1, 1, 0] for k in keys))
