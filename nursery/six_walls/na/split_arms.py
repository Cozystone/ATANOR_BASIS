"""split_arms.py (12-30 11:47, seat na): the moving test lived in ONE program instead of twelve (all births and arms side by side: the same looks, a quarter of the time).
   One file with many brains -> one file a birth, in the order the frozen judge wants: birth, one house, four, many[, childhood only].   Nothing is counted here.
   python -X utf8 split_arms.py ALL NAME ARMS        reads closed_ALL_{0,1,2}.pt (brains: birth by birth, ARMS brains each), writes closed_NAME{birth}_{0,1,2}.pt
   python -X utf8 split_arms.py check FILE.pt        a brain read from its own piece = the same brain read from the whole, to the last digit"""
import sys, os, torch, numpy as np; H = os.path.dirname(os.path.abspath(__file__)) + '/'
def piece(z, bs):      # the lives of the brains bs, in that order
    n = 2 * z['lives']; ix = torch.cat([torch.arange(b * n, b * n + n) for b in bs]); T = n * len(z['brains']); f = lambda v: v[..., ix].clone() if v.dim() == 2 and v.shape[0] == 4 and v.shape[1] == T else v[ix].clone()
    for o in z['out']:
        for k, v in o.items(): assert T in v.shape and (v.shape[0] == T or v.shape == (4, T)), (k, v.shape)
    return {**z, 'brains': [z['brains'][b] for b in bs], 'out': [{k: f(v) for k, v in o.items()} for o in z['out']]}
if sys.argv[1] == 'check':
    import walk_read as W; f = sys.argv[2]; z = torch.load(f, map_location='cpu', weights_only=False); whole = W.Walk(f); worst = 0.
    for b in range(len(z['brains'])):
        torch.save(piece(z, [b]), H + 'piece_closed.pt'); p = W.Walk(H + 'piece_closed.pt')
        for x, y in ((whole.first(b), p.first(0)), (whole.use(b), p.use(0)), (W.down(whole, b, 0), W.down(p, 0, 0))): worst = max(worst, max(float(np.nanmax(np.abs(np.asarray(i) - np.asarray(j)))) for i, j in zip(x, y)))
    print('largest difference between a brain read from the whole and from its piece:', worst)
else:
    ALL, NAME, A = sys.argv[1], sys.argv[2], int(sys.argv[3])
    for k in range(3):
        z = torch.load(H + f'closed_{ALL}_{k}.pt', map_location='cpu', weights_only=False); assert len(z['brains']) % A == 0, len(z['brains'])
        for i in range(len(z['brains']) // A): b = z['brains'][i * A]; assert b in ('4283', '4284', '4285', '4286'), b; torch.save(piece(z, list(range(i * A, i * A + A))), H + f'closed_{NAME}{b}_{k}.pt')
    print('split', ALL, '->', NAME, 'births', len(z['brains']) // A, 'arms', A, 'lives', z['lives'])
