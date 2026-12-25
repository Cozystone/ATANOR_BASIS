"""checker, room H.
(1) the rote being's sharpness was picked on the exam itself (.667 was the best of many).  Here it is picked without the exam: each childhood word in turn is taken away from the rote list and asked as if it were new, among childhood kin; the sharpness best there is then used in the exam.
(2) own per-word reading of the practice infants: only the very first scene of each life (nothing can be ruled out by earlier scenes), judge slow5, no code of the cheater's.
   python v_H.py N SEED"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
HH = importlib.import_module('cheat_H'); N, SEED, WHAT = int(argv[1]), int(argv[2]), argv[3]; Q, SAY, THING, HEARD = HH.Q, HH.SAY, HH.THING, HH.HEARD; I = S5.I
def scenes(fam, n, g, food=None):
    """n scenes of three kin of a 2 x 2 family; food = its first member.  -> word number, looks n 3 8 (food first), kind (0 food alone in its shape, 1 alone in its skin, 2 both shared)"""
    f = I.QUAD[fam]; f = f if food is None else f[(f[:, 0] * 6 + f[:, 1]) == food]
    a, b, x, y = f[torch.randint(0, len(f), (n,), generator=g)].T; out = torch.randint(0, 3, (n,), generator=g); sh, sk = torch.stack([a, a, x, x], 1), torch.stack([b, y, b, y], 1); at = torch.tensor([[0, 2, 3], [0, 1, 3], [0, 1, 2]])[out]; q = sh.gather(1, at) * 6 + sk.gather(1, at)
    kind = torch.where(out == 0, 0, torch.where(out == 1, 1, 2)); same_shape = (sh.gather(1, at)[:, 1:] == a[:, None]).any(1); same_skin = (sk.gather(1, at)[:, 1:] == b[:, None]).any(1); kind = torch.where(~same_shape & same_skin, 0, torch.where(same_shape & ~same_skin, 1, 2)); return a * 6 + b, THING[q], kind
def rote(word, looks, width, known):
    d = ((SAY[word][:, None] - SAY[known]) ** 2).sum(2); w = (-(d - d.amin(1, keepdim=True)) * width).softmax(1); want = w @ THING[known]; return -((looks - want[:, None]) ** 2).sum(2)
def line(word, looks, known, mul=None):
    X = torch.cat([SAY[known], torch.ones(len(known), 1)], 1); W = torch.linalg.solve(X.T @ X + 1e-3 * torch.eye(9), X.T @ THING[known]); want = torch.cat([SAY[word], torch.ones(len(word), 1)], 1) @ W; return -((looks - want[:, None]) ** 2).sum(2)
def right_(z, kind, g): z = z + 1e-6 * torch.rand(z.shape, generator=g); r = (z.argmax(1) == 0).float(); return [float(r[kind == j].mean()) for j in range(3)]
if 'rote' in WHAT:
    g = torch.Generator().manual_seed(SEED); he = HEARD.nonzero()[:, 0]; grid = (.25, .35, .5, .7, .8, .9, 1., 1.1, 1.25, 1.5, 2., 3., 4., 6., 8., 1e3); print('sharpness | left-out childhood words: right in the three kinds of scene, lowest | the twelve exam words: right, lowest')
    best = None
    for w in grid:
        a = torch.zeros(3); c = torch.zeros(3)
        for q in he.tolist(): word, looks, kind = scenes(False, N // 8, g, food=q); known = he[he != q]; r = (rote(word, looks, w, known) + 1e-6 * torch.rand(len(word), 3, generator=g)).argmax(1) == 0; a += torch.stack([(r & (kind == j)).sum() for j in range(3)]); c += torch.stack([(kind == j).sum() for j in range(3)])
        lo = a / c; word, looks, kind = scenes(True, 4 * N, g); ex_ = right_(rote(word, looks, w, he), kind, g); print(f'{w:8.2f} |', ' '.join(f'{x:.3f}' for x in lo.tolist()), f'| {float(lo.min()):.3f} |', ' '.join(f'{x:.3f}' for x in ex_), f'| {min(ex_):.3f}', flush=True)
        if best is None or float(lo.min()) > best[0]: best = (float(lo.min()), w, min(ex_))
    print('picked without the exam: sharpness', best[1], 'lowest kind on the exam', round(best[2], 3), '(line .55)')
    a, c = torch.zeros(3), torch.zeros(3)
    for q in he.tolist(): word, looks, kind = scenes(False, N // 8, g, food=q); known = he[he != q]; r = line(word, looks, known).argmax(1) == 0; a += torch.stack([(r & (kind == j)).sum() for j in range(3)]); c += torch.stack([(kind == j).sum() for j in range(3)])
    word, looks, kind = scenes(True, 4 * N, g); print('one matrix from sound to look: left-out childhood words', ' '.join(f'{x:.3f}' for x in (a / c).tolist()), '| exam', ' '.join(f'{x:.3f}' for x in right_(line(word, looks, he), kind, g)))
    print('the same rote being in the real exam reading (strict.py):', end=' '); say('', room_H(HH.mk(HH.Rote, width=best[1]), N, SEED))
if 'infants' in WHAT:
    ex_ = (~HEARD).nonzero()[:, 0]; ALL = []
    G = {}
    for b in range(4271, 4287): G.setdefault(GIFTS[b], []).append(b)
    for op, bs in G.items():
        hit, tot = torch.zeros(len(bs), 3, 36), torch.zeros(len(bs), 3, 36); p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt') for b in bs])
        class Done(Exception): pass
        def spy(w, c, d, on, a, e, r, h, ask, look, store, felt, el):
            food = w.v.argmax(1); i = torch.arange(len(food)); sh = (look[..., None, :4] - I.SHAPE * .7).abs().sum(3).argmin(2); sk = (look[..., None, 4:] - I.SKIN * .7).abs().sum(3).argmin(2); a0, b0 = sh[i, food], sk[i, food]; ssh, ssk = (sh == a0[:, None]).sum(1) > 1, (sk == b0[:, None]).sum(1) > 1; kind = torch.where(~ssh & ssk, 0, torch.where(ssh & ~ssk, 1, 2)); q = a0 * 6 + b0; m = i // (len(food) // len(bs)); hit.view(-1).index_add_(0, (m * 3 + kind) * 36 + q, h.float()); tot.view(-1).index_add_(0, (m * 3 + kind) * 36 + q, ask.float()); raise Done
        for k in range(4):
            try: S5.judge(p, 'H', N, SEED + k, op, 1., spy=spy)
            except Done: pass
        r = (hit / tot.clamp(min=1))[..., ex_]; ALL.append(r);
        for m, b in enumerate(bs): print(b, 'right at the first word of a life, by exam word, lowest of the three kinds of scene:', ' '.join(f'{x:.2f}' for x in r[m].amin(0).tolist()), f'| over the words, by kind {" ".join("%.3f" % x for x in (hit[m].sum(1) / tot[m].sum(1)).tolist())} | words at .50 or more in every kind: {int((r[m].amin(0) >= .5).sum())} of 12, under .33 in some kind: {int((r[m].amin(0) < .333).sum())}', flush=True)
    R = torch.cat(ALL); print('words (shape, skin)', [tuple(Q[q].tolist()) for q in ex_.tolist()]); print('mean over the sixteen of the lowest kind', ' '.join(f'{x:.2f}' for x in R.amin(1).mean(0).tolist())); print('infants in which the word is under .33 in some kind', (R.amin(1) < .333).sum(0).tolist()); print('questions a cell at least', int(tot[..., ex_].min()))
