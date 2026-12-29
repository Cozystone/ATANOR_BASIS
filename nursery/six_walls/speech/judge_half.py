"""Reads the lines of lines_half.txt off the files half_*.json (dice 101): python judge_half.py SEED"""
import json, sys, numpy as np; SEED = sys.argv[1]; B = ['4286', '4283', '4284', '4285']; J = {}
for b in B:
    J[b] = {}
    for tag in ('_a', '_b'):
        try: d = json.load(open(f'half_{b}_{SEED}_0{tag}.json'))
        except OSError: continue
        res = np.array(d['res'])
        for m, w in enumerate(d['ways']):
            rows = d['rows'][3:]; h = sum(r[f'h{k}'][m] for r in rows for k in range(3)); n = sum(r[f'n{k}'][m] for r in rows for k in range(3)); J[b].setdefault(w, dict(ex=res[:, :, m], live=h / max(n, 1), n=int(n), whole=d['rows'][-1]['belly'][m] / d['Q'] / d['N'], tag=tag))
mid = lambda e: e[:2, 1:4].mean(); no = lambda e: e[3, 1:4].mean(); f = lambda x: '%.3f' % x; A = 'image noheed'
g = lambda name, fn, ok: print(f'{name:64s} | ' + ' | '.join((lambda v: f"{f(v)} {'yes' if ok(v) else 'NO '}")(fn(J[b])) if J[b] else '-' for b in B))
print(' ' * 64, '|', ' | '.join(B)); 
g('(1) now: held over no word (not above .10)', lambda x: mid(x['whole']['ex']) - no(x['whole']['ex']), lambda v: v <= .10)
g('(2) calls to mind: held over no word (above .15)', lambda x: mid(x[A]['ex']) - no(x[A]['ex']), lambda v: v > .15)
g('(3) living, told 1-10 looks before the view: over the deaf (.15)', lambda x: x[A]['live'] - x['deaf']['live'], lambda v: v > .15)
g('(4) her memory emptied: distance from no word (within .05)', lambda x: mid(x[A + ' forget']['ex']) - no(x[A + ' forget']['ex']), lambda v: abs(v) <= .05)
g('(5) said while it lies there: goes at once (.85)', lambda x: x[A]['ex'][:3, 0].mean(), lambda v: v > .85)
g('(6) another food in between, 1 and 2 looks: over no word (.10)', lambda x: x[A]['ex'][2, 1:3].mean() - x[A]['ex'][3, 1:3].mean(), lambda v: v > .10)
for w in [A, 'whole', 'deaf', A + ' forget', A + ' nocore', A + ' void', 'loop', 'tape', 'rule', 'six', 'lot']:
    if all(w in J[b] for b in B if J[b]): print(f'{w:22s} | whole ' + ' '.join('%.2f' % J[b][w]['whole'] for b in B if J[b]) + ' | living, held ' + ' '.join('%.2f' % J[b][w]['live'] for b in B if J[b]) + ' | exam 0 ' + ' '.join('%.2f' % J[b][w]['ex'][:2, 0].mean() for b in B if J[b]) + ' | 1-4 ' + ' '.join('%.2f' % mid(J[b][w]['ex']) for b in B if J[b]) + ' | 8 ' + ' '.join('%.2f' % J[b][w]['ex'][:2, 4].mean() for b in B if J[b]) + ' | no word ' + ' '.join('%.2f' % no(J[b][w]['ex']) for b in B if J[b]) + ' | other food 1, 2 ' + ' '.join('%.2f' % J[b][w]['ex'][2, 1:3].mean() for b in B if J[b]) + ' | fed once ' + ' '.join('%.2f' % J[b][w]['ex'][4, 1:4].mean() for b in B if J[b]))
