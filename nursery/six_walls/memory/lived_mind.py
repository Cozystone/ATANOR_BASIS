"""lived_mind.py KINDS LIVES VISITS SHEET FILE[:copies] ..     (seat 기억, 12-30 08:20 ; asked for by the lead and na: two rulers side by side, "with a newborn mind" and "with the mind she lives with") ; processor only, links are never touched
For every brain (a birth's file, or a list of copies d{part}.pt of a run), in rooms of a kind never seen (sheet), had she to take one of the three things: the share of the looks the exam asks about at which the thing she leans to most is the right one.
  new     every visit (64 looks, another room) from an empty mind
  on      one uncut life in that kind, the mind goes on from visit to visit ; the first two visits are not counted
  life    every visit begins with the mind she had when her links were saved (m{part}.pt beside d{part}.pt, written by join_life2.py from 12-30 08:20 on) ; only for files that have one
In all three the belly is set to a half at every door, so that nothing but the mind is different.   Mean and, behind it, twice the standard error over the lives.
Compare: a copy that lived the kind with (a) its own birth, links shut, in the same way ; (b) a copy that lived as long without that kind."""
import sys, os; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I, time
for x in os.environ.get('ROOMFILES', 'roomLot,roomTie').split(','): x and __import__(x)
torch.set_num_threads(int(os.environ.get('TH', 3))); torch.set_grad_enabled(False); OP, A = gift.OP, I.A; KINDS, N, V, SHEET = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]); assert os.environ.get('JUDGE') == '1' or not set(KINDS) & set('CESzc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲'); base = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'])
def brains(f):
    f, *c = f.split(':') if f[1:2] != ':' else (lambda q: (f[:2] + q[0], *q[1:]))(f[2:].split(':')); z = torch.load(f, map_location='cpu', weights_only=False)
    if not isinstance(z, list): return [(os.path.basename(f)[-12:-8], J.load([f]), None)]
    m = os.path.join(os.path.dirname(f), 'm' + os.path.basename(f)[1:]); mind = torch.load(m, map_location='cpu', weights_only=False) if os.path.exists(m) else None; name = os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f)[1:-3]
    return [(f'{name}:{i}', {k: (z[i][k][None].float() if k in z[i] else v.float()) for k, v in base.items()}, None if mind is None else ([x[i:i + 1].float() for x in mind[0]['st']], mind[0]['felt'][i:i + 1].float())) for i in ([int(x) for x in c[0].split(',')] if c else range(len(z)))]
B = [b for f in ARG[4:] for b in brains(f)]; M = len(B); NN = M * N; p = {k: torch.cat([b[1][k].float() for b in B]) for k in base}; p['bank.trust'][:, 0] = float(np.log(.3)); fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N); new = lambda: (J.fresh(M, N, opts=OP), torch.zeros(NN, 17))
def visit(k, st, felt, seed):      # every brain meets the same N rooms
    W_ = [I.WORLDS[k](N, torch.Generator().manual_seed(seed), True) for _ in range(M)]; hit, tot, rest = torch.zeros(M, N), torch.zeros(M, N), torch.zeros(M); q = lambda x: x.view(M, N, *x.shape[1:])
    for x in W_: x.floor, x.harm, x.room, x.wide = .2, 1., k, N
    for t in range(64):
        for x in W_: x.sense()
        look = torch.cat([x.look.float() for x in W_]); snd = torch.cat([x.sound.float() if torch.is_tensor(x.sound) else torch.zeros(N, 8) for x in W_]); lamp = torch.cat([fl(x.lamp) for x in W_]); bl = torch.cat([x.store.float() for x in W_]); al = torch.cat([x.alive.float() for x in W_]); lg, _, _, st = J.beat(p, q(look), q(bl), q(lamp), q(snd), q(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); r_, e_ = [], []
        for m, x in enumerate(W_):
            i = slice(m * N, m * N + N); best = x.best.clone() if torch.is_tensor(getattr(x, 'best', None)) else torch.full((N,), 3); wire = x.wire if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A).expand(N, A); r, e, ok, pr, _ = x.step(a[i]); on = pr.float() * (best < 3).float(); hit[m] += (wire.gather(1, lg[i].masked_fill(wire == 3, -1e9).argmax(1, keepdim=True))[:, 0] == best).float() * on; tot[m] += on; r_.append((x.savour if hasattr(x, 'savour') else r).float()); e_.append(e); rest[m] += (a[i] == 3).float().mean() / 64
        felt = J.felt_of(look, torch.cat(e_), a, torch.cat(r_), al)
    return hit, tot, rest, st, felt
def count(rows): H, T_ = sum(r[0] for r in rows), sum(r[1] for r in rows); s = H.sum(1) / T_.sum(1); w = H / T_.clamp(min=1); return s, 2 * w.std(1) / N ** .5, sum(r[2] for r in rows) / len(rows)
t0 = time.time(); OUT = {}
for k in KINDS:
    seed = lambda v: SHEET + 1000 * ord(k) + v; OUT[k, 'new'] = count([visit(k, *new(), seed(v)) for v in range(2, V)]); s, rows = new(), []
    for v in range(V): *q_, st, felt = visit(k, *s, seed(v)); s = (st, felt); rows.append(q_)
    OUT[k, 'on'] = count(rows[2:])
    if any(b[2] for b in B):
        full = tuple(torch.cat([(b[2][0][i] if b[2] else x[:1, :1]).expand(1, N, *x.shape[2:]) for b in B]).clone() for i, x in enumerate(J.fresh(1, 1, opts=OP))); felt = torch.cat([(b[2][1] if b[2] else torch.zeros(1, 17)).expand(N, 17) for b in B]).clone(); OUT[k, 'life'] = count([visit(k, full, felt, seed(v)) for v in range(2, V)])
    print(f'# {k} {time.time() - t0:.0f} s', flush=True)
for m, b in enumerate(B): print(f'{b[0]:16s} | ' + ' | '.join(f'{k} ' + '  '.join(f'{w} {float(OUT[k, w][0][m]):.3f}~{float(OUT[k, w][1][m]):.3f}(r{float(OUT[k, w][2][m]):.2f})' for w in ('new', 'on', 'life') if (k, w) in OUT and (w != 'life' or b[2])) for k in KINDS), flush=True)
