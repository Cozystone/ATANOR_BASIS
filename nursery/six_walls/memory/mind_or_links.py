"""mind_or_links.py KINDS LIVES VISITS SHEET    (seat 기억, 12-30 07:58, wall 6 ; processor only ; asked by the lead: let the night do for what was lived in new rooms what it does for home, "the empty mind does as the full mind did")
Before that night is built: does the full mind know anything of a new KIND of room that the empty mind does not?  Links are not touched here.  Four births, and the same four after join1's four days (form 1, copies 0 5 7 9 of d32).
  empty   every visit (64 looks, another room of the kind) from an empty mind and a belly of .5
  same    one uncut life in that kind: mind and belly go on from visit to visit
  after   the mind is full of another kind (l) first, and then as 'same'
Counted: had she to take one of the three (share of the looks the exam asks about where the thing she leans to most is the right one), at the 1st, 2nd-4th, 5th-8th, later visits ; belly, rests.   If 'same' climbs above 'empty' from visit to visit, there is something for a night to lay down ; if not, the night has nothing to teach from."""
import sys, os; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836'); os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I, roomLot, roomTie, time
torch.set_num_threads(int(os.environ.get('TH', 3))); torch.set_grad_enabled(False); OP, A = gift.OP, I.A; KINDS, N, V, SHEET = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]); assert not set(KINDS) & set('CESzc7jnqv㉦㉧㉨㉩㉪㉫㉬㉭㉮㉯㉰㉱㉲')
base = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in (4283, 4284, 4285, 4286)]); z = torch.load('night/live/join1/d32.pt', map_location='cpu', weights_only=False); p = {k: torch.cat([v.float(), torch.stack([z[i][k].float() if k in z[i] else v[b].float() for b, i in enumerate((0, 5, 7, 9))])]) for k, v in base.items()}; p['bank.trust'][:, 0] = float(np.log(.3)); M = 8; NN = M * N
def visit(k, st, felt, belly, seed):
    # every brain meets the same rooms: the room is drawn M times from the same dice, so its things and order are alike as long as nothing in it is drawn by what she does
    W_ = []
    for m in range(M): G = torch.Generator().manual_seed(seed); x = I.WORLDS[k](N, G, True); x.floor, x.harm, x.room, x.wide, x.store = .2, 1., k, N, belly[m * N:m * N + N].clone(); W_.append(x)
    hit, tot, rest, bel = torch.zeros(M), torch.zeros(M), torch.zeros(M), torch.zeros(M); fl = lambda a: a.float() if torch.is_tensor(a) else torch.zeros(N)
    for t in range(64):
        for x in W_: x.sense()
        look = torch.cat([x.look.float() for x in W_]); snd = torch.cat([x.sound.float() if torch.is_tensor(x.sound) else torch.zeros(N, 8) for x in W_]); lamp = torch.cat([fl(x.lamp) for x in W_]); bl = torch.cat([x.store.float() for x in W_]); al = torch.cat([x.alive.float() for x in W_]); q = lambda x: x.view(M, N, *x.shape[1:]); lg, _, _, st = J.beat(p, q(look), q(bl), q(lamp), q(snd), q(felt), st, OP); lg = lg.reshape(NN, A); a = lg.argmax(1); r_, e_ = [], []
        for m, x in enumerate(W_):
            i = slice(m * N, m * N + N); best = x.best.clone() if torch.is_tensor(getattr(x, 'best', None)) else torch.full((N,), 3); wire = x.wire if torch.is_tensor(getattr(x, 'wire', None)) else torch.arange(A).expand(N, A); r, e, ok, pr, _ = x.step(a[i]); on = pr.float() * (best < 3).float(); hit[m] += ((wire.gather(1, lg[i].masked_fill(wire == 3, -1e9).argmax(1, keepdim=True))[:, 0] == best).float() * on).sum(); tot[m] += on.sum(); r_.append((x.savour if hasattr(x, 'savour') else r).float()); e_.append(e); rest[m] += (a[i] == 3).float().mean() / 64; bel[m] += x.store.mean() / 64
        felt = J.felt_of(look, torch.cat(e_), a, torch.cat(r_), al)
    return hit, tot, rest, bel, st, felt, torch.cat([x.store.float() for x in W_])
new = lambda: (J.fresh(M, N, opts=OP), torch.zeros(NN, 17), torch.full((NN,), .5)); f = lambda x: ' '.join('%.2f' % float(v) for v in x); t0 = time.time(); GROUPS = [(0, 1), (1, 4), (4, 8), (8, V)]
def say(name, rows): H, T_, R, B = [torch.stack([r[i] for r in rows]) for i in range(4)]; print(f'{name:14s} | ' + ' | '.join(f'visit {a + 1}-{b}: born {f((H[a:b].sum(0) / T_[a:b].sum(0))[:4])} ({float((H[a:b, :4].sum() / T_[a:b, :4].sum())):.3f}) lived {f((H[a:b].sum(0) / T_[a:b].sum(0))[4:])} ({float((H[a:b, 4:].sum() / T_[a:b, 4:].sum())):.3f})' for a, b in GROUPS if b > a) + f' | belly {float(B.mean()):.2f} rests {float(R.mean()):.2f} | {time.time() - t0:.0f} s', flush=True)
def uncut(k, n, start=None, fresh=(), half=False):      # one life going on ; fresh: which parts of the mind are made new at every door ; half: the belly is set to a half at every door (the lead, 08:00)
    s, rows, F = start or new(), [], J.fresh(M, N, opts=OP)
    for v in range(n): st = tuple(b if i in fresh else x for i, (x, b) in enumerate(zip(s[0], F))); *q_, st, felt, belly = visit(k, st, s[1], torch.full_like(s[2], .5) if half else s[2], SHEET + 1000 * ord(k) + v); rows.append(q_); s = (st, felt, belly)
    return rows
print('parts of the mind:', ' '.join(f'{i}:{tuple(x.shape[2:])}' for i, x in enumerate(J.fresh(1, 1, opts=OP))), flush=True)
for k in KINDS: say(k + ' empty', [visit(k, *new(), SHEET + 1000 * ord(k) + v) for v in range(V)]); say(k + ' same', uncut(k, V)); say(k + ' same, half', uncut(k, V, half=True))
n_ = len(J.fresh(1, 1, opts=OP))      # what of the mind misleads her in the next room?  the same life, one part of the mind new at every door
for k in KINDS:
    for name, fr in (('all new', range(n_)), ('core new', (0, 2)), ('sheets new', (1,)), ('hand new', (3,)), ('board new', (4,)), ('trust new', (5,)), ('board+trust', (4, 5)), ('all but board', [i for i in range(n_) if i not in (4,)]), ('all but trust', [i for i in range(n_) if i not in (5,)])): say(k + ' ' + name, uncut(k, 10, fresh=set(fr)))
for k in KINDS:
    s = new()
    for v in range(8): *_, st, felt, belly = visit('l', *s, SHEET + 7 + v); s = (st, felt, belly)
    say(k + ' after l', uncut(k, 10, s))
