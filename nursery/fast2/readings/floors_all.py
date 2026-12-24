# all sixteen by the independent judge: gaps by the rule, by his stronger floors, by the strongest habits he found anywhere
import json, collections
D = collections.defaultdict(dict)
for f in ('judged.jsonl', 'others.jsonl'):
    for l in open('tmp/g3red/clean-judge/' + f, encoding='utf-8'): d = json.loads(l); D[d['birth'], d['age'], d['room']][d['condition']] = d['right']
print('conditions', collections.Counter(tuple(sorted(v)) for v in D.values()))
rule = dict(A=.61, G=.5, K=.52, N=.69, P=.34, R=.52); mine = dict(A=.6985, D=.4815, G=.5, K=.60, N=.667, P=.4675, R=.643); ext = {**mine, 'A': .7241, 'D': .75, 'P': .5093}
def gap(b, u, k, fl): v = D[b, u, k]; return v['memory'] - (max(v['silent'], v['swapped']) if k == 'H' and 'silent' in v else max([x for c, x in v.items() if c == 'wiped'] + [fl.get(k, 0)]))
B = sorted({b for b, *_ in D}); print('H judged for', sorted({b for b, u, k in D if k == 'H' and 'silent' in D[b, u, k]})); rooms_ = sorted({k for *_, k in D}); print(len(B), 'births, rooms', rooms_)
for nm, fl in (('the rule', rule), ('his stronger floors', mine), ('the strongest habits', ext)):
    ok = {b: all(gap(b, u, k, fl) >= .15 for u in (1900, 2000) for k in rooms_ if (b, u, k) in D) for b in B}; print(f'{nm:22s} pass at both ages: {sum(ok.values())} of {len(B)}', [b for b in B if ok[b]]); low = sorted((round(gap(b, u, k, fl), 4), b, u, k) for (b, u, k) in D)[:8]; print('   narrowest', low); c = collections.Counter(k for b in B for k in rooms_ if any((b, u, k) in D and gap(b, u, k, fl) < .15 for u in (1900, 2000))); print('   births held by room', dict(c))
