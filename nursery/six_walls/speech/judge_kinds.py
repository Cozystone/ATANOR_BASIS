"""judge_kinds.py TAG DICE [births...]: reads kinds_{birth}_{dice}{tag}.json against lines_kinds.txt"""
import sys, json, os, numpy as np
TAG, DICE = sys.argv[1], sys.argv[2]; BB = sys.argv[3:] or ['4286', '4283', '4284', '4285']; S = 'WORK/mouth/'
J = {b: json.load(open(S + f'kinds_{b}_{DICE}{TAG}.json')) for b in BB if os.path.exists(S + f'kinds_{b}_{DICE}{TAG}.json')}
nm = {'4286': 'home'}; EX = ['called', 'not called', 'fed once']
def share(r, half=None):      # r: [SAME, LIKE, stranger, rests][life]
    v = np.array(r, float); v = v if half is None else v[:, half::2]; m = v.mean(1); return m[0] / max(m[0] + m[1], 1e-9)
def err(r):      # how sure: lives drawn again
    v = np.array(r, float); g = np.random.RandomState(0); return np.std([(lambda m: m[0] / max(m[0] + m[1], 1e-9))(v[:, g.randint(0, v.shape[1], v.shape[1])].mean(1)) for _ in range(400)])
ages = next(iter(J.values()))['ages']; W = next(iter(J.values()))['ways']; f = lambda x: ' '.join('%.2f' % v for v in x)
for x, e in enumerate(EX):
    print('==', e, '| share of SAME among SAME and LIKE, chance .50, at looks', ages)
    for m, w in enumerate(W):
        for b, d in J.items():
            R = d['res']; print(f"{w:16s} {nm.get(b, b):5s} | " + f([share([R[a][x][c][m] for c in range(4)]) for a in range(len(ages))]) + f" | named so far " + ' '.join('%.0f' % d['named'][a][m] for a in range(len(ages))) + f" | late (last two ages) {np.mean([share([R[a][x][c][m] for c in range(4)]) for a in (-2, -1)]):.3f} (+- {np.mean([err([R[a][x][c][m] for c in range(4)]) for a in (-2, -1)]) / 2 ** .5:.3f}) | first half is the kind {np.mean([share([R[a][x][c][m] for c in range(4)], 0) for a in (-2, -1)]):.2f}, last half {np.mean([share([R[a][x][c][m] for c in range(4)], 1) for a in (-2, -1)]):.2f}")
L = lambda b, x, w, half=None: np.mean([share([J[b]['res'][a][x][c][W.index(w)] for c in range(4)], half) for a in (-2, -1)])
print('\nLINES (lines_kinds.txt), births', [nm.get(b, b) for b in J])
for x, e in ((0, 'call'), (2, 'food')):
    a = [(L(b, x, 'names') > .60 and L(b, x, 'names') - L(b, x, 'loose') >= .05 and L(b, x, 'names') - L(b, x, 'deaf') >= .05) for b in J]; c = [(L(b, x, 'names law') > .60 and L(b, x, 'names law') - L(b, x, 'loose law') >= .05) for b in J]; r = [(L(b, x, 'names law', 0) > .55 and L(b, x, 'names law', 1) > .55) for b in J]
    print(f'(1) frozen brain knows, {e}: {a} (needs 3) | names {f([L(b, x, "names") for b in J])} loose {f([L(b, x, "loose") for b in J])} deaf {f([L(b, x, "deaf") for b in J])}'); print(f'(2) ceiling, {e}: {c} (needs all) | names law {f([L(b, x, "names law") for b in J])} loose law {f([L(b, x, "loose law") for b in J])}'); print(f'(3) both ways round, {e}: {r} (needs 3) | first half {f([L(b, x, "names law", 0) for b in J])} last half {f([L(b, x, "names law", 1) for b in J])}')
print('wholeness, last two sixths:'); [print(f"  {w:16s} " + f([np.mean([d['bel'][-1][m], d['bel'][-2][m]]) for d in J.values()]) + '   eats ' + f([np.mean([d['eat'][-1][m], d['eat'][-2][m]]) for d in J.values()])) for m, w in enumerate(W)]
