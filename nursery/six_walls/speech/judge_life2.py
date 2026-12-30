"""judge_life.py TAG DICE [births] : the lines of lines_life.txt, read off klife_*.json"""
import json, os, sys, numpy as np; PRE = os.environ.get('PRE', 'klife2'); TOP = float(os.environ.get('TOP', .65)); TAG, DICE = sys.argv[1], sys.argv[2]; BR = sys.argv[3].split(',') if len(sys.argv) > 3 else ['4286', '4283', '4284', '4285']; Z = {}
for b in BR:
    try: Z[b] = json.load(open(f'{PRE}_{b}_{DICE}{TAG}.json'))
    except FileNotFoundError: print('not there yet', b)
BR = [b for b in BR if b in Z]; W = Z[BR[0]]['ways']; two = lambda o: o[0] / np.maximum(o[0] + o[1], 1e-9)
def share(b, w, x, lo, hi, half=None):      # doors lo..hi (from nought) ; the two sums over the lives, then the share
    r = np.array([Z[b]['res'][a] for a in range(lo, hi)])[:, x, :, W.index(w)]; r = r[..., {None: slice(None), 0: slice(1, None, 2), 1: slice(0, None, 2)}[half]]; return float(two(r.sum((0, 2)))), float(np.std([two(r[:, :, q].sum(0)) for q in range(r.shape[2])]) / r.shape[2] ** .5)
H = len(Z[BR[0]]['res']); mid = H // 2; f = lambda v: ' '.join('%.2f' % x for x in v); nm = {2: 'FOOD (fed once, no word)', 0: 'CALL (named once, called)', 1: 'the same, not called'}
for x in (2, 0, 1):
    print('==', nm[x], '| SAME among SAME and LIKE, chance .50, at the door of home 1 ..', H)
    for w in W:
        for b in BR: print(f'{w:18s} {b} | ' + f([share(b, w, x, h, h + 1)[0] for h in range(H)]) + ' | homes 1-2 %.2f, late %.2f (+- %.2f)' % (share(b, w, x, 0, 2)[0], *share(b, w, x, mid, H)) + ' | late, kind in the first half %.2f, in the last %.2f' % (share(b, w, x, mid, H, 1)[0], share(b, w, x, mid, H, 0)[0]))
print('== living, late homes: wholeness | meals a look | rests')
wh = {(b, w): float(np.array(Z[b]['bel'])[mid:, W.index(w)].mean()) for b in BR for w in W}; ea = {(b, w): float(np.array(Z[b]['eat'])[mid:, W.index(w)].mean()) for b in BR for w in W}
for w in W: print(f'{w:18s} ' + ' '.join('%.3f' % wh[b, w] for b in BR) + ' | ' + ' '.join('%.3f' % ea[b, w] for b in BR) + (' | after a move, looks with the new food before her until she takes it ' + ' '.join('%.2f' % float(np.array(Z[b]['slow'])[mid:, W.index(w)].mean()) for b in BR) if 'slow' in Z[BR[0]] else ''))
if 'names guess' in W:
    L = lambda b, w, x: share(b, w, x, mid, H)[0]; g, l, d = 'names guess', 'loose guess', 'deaf guess'
    print('LINES, births', BR); print('(1) food late', f([L(b, g, 2) for b in BR]), '| loose', f([L(b, l, 2) for b in BR]), '| deaf', f([L(b, d, 2) for b in BR]), '->', [L(b, g, 2) > TOP and L(b, g, 2) - max(L(b, l, 2), L(b, d, 2)) > .10 for b in BR], '(needs all)')
    print('(2) both ways round', [share(b, g, 2, mid, H, 0)[0] > .6 and share(b, g, 2, mid, H, 1)[0] > .6 for b in BR], '(needs 3)'); print('(3) late less homes 1-2', f([L(b, g, 2) - share(b, g, 2, 0, 2)[0] for b in BR]), [L(b, g, 2) - share(b, g, 2, 0, 2)[0] > .15 for b in BR], '(needs all)')
    D = lambda b, w: L(b, w, 0) - L(b, w, 1)
    print("(4') called less not called, late", f([D(b, g) for b in BR]), '| loose', f([D(b, l) for b in BR]), '| still eye', f([D(b, 'names') for b in BR]) if 'names' in W else '', [D(b, g) > .10 and D(b, g) - D(b, l) > .07 for b in BR], '(needs 3)')
    print("(5') wholeness over deaf", ' '.join('%+.3f' % (wh[b, g] - wh[b, d]) for b in BR), '| over the still eye', ' '.join('%+.3f' % (wh[b, g] - wh[b, 'names']) for b in BR) if 'names' in W else '', [wh[b, g] - wh[b, d] > .03 and wh[b, g] - wh.get((b, 'names'), 0) > .015 for b in BR], '(needs 3)')
