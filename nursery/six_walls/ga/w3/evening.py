"""evening.py (ga, 12-30 03:35) : the evening rooms of maknae_twins.py for twins whose LINKS have changed while they lived, each with a brain and a memory of its own.     processor only, nothing is learnt here
   python evening.py WORLDS TWINS BRAINS STATES DAY DAY ..  | python self4.py          BRAINS and STATES: paths with {} for the day.   BELLY=1 full
   BRAINS{day}  a list of WORLDS x TWINS dicts of weights (as out1/d6.pt), twins of one world side by side.      STATES{day}  a dict: st (as out1_state.pt: the seven parts, copies first, one life each), plays (copies x 3: how often it touched red, blue, yellow that day; may be left out)
   State 0 as it is ; on the last day also 1 its memory emptied, 2 its own links with the memory of the next twin, 3 the links of the next twin with its own memory."""
import os, sys, io; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; W, C, BR, ST, DAYS = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], [int(x) for x in sys.argv[5:]]; BELLY = float(os.environ.get('BELLY', 1.)); BR, ST = os.path.abspath(BR), os.path.abspath(ST); sys.argv = ['x', '-']; sys.path.insert(0, 'WORK/mouth'); sys.stdout.reconfigure(encoding='utf-8')
import torch, itertools; from inner import J, OP; import eye8; torch.set_num_threads(4); torch.set_grad_enabled(False); LOOKS = eye8.look(torch.tensor([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])); PERM = torch.tensor(list(itertools.permutations(range(3)))); M = W * C; nxt = torch.tensor([w * C + (c + 1) % C for w in range(W) for c in range(C)])
def brains(L):
    f = []
    for d in L: b = io.BytesIO(); torch.save({k: torch.as_tensor(v) for k, v in d.items()}, b); b.seek(0); f.append(b)
    return J.load(f)
rest = {}
for d in DAYS:
    L = torch.load(BR.format(d), map_location='cpu', weights_only=False)[:M]; z = torch.load(ST.format(d), map_location='cpu', weights_only=False); st = tuple(x[:M, :1] for x in z['st']); plays = z.get('plays', torch.zeros(M, 3)); p, q = brains(L), brains([L[int(k)] for k in nxt]) if d == DAYS[-1] else None
    for s in (0, 1, 2, 3) if d == DAYS[-1] else (0,):
        S = J.fresh(M, 1, opts=OP) if s == 1 else tuple(x[nxt] for x in st) if s == 2 else st; pr = []
        for r in PERM: lg = J.beat(q if s == 3 else p, LOOKS[r].expand(M, 1, 3, 8), torch.full((M, 1), BELLY), torch.zeros(M, 1), torch.zeros(M, 1, 8), torch.zeros(M, 1, 17), S, OP)[0]; w = lg[:, 0].softmax(1); b = torch.zeros(M, 4); b[:, r] = w[:, :3]; b[:, 3] = w[:, 3]; pr.append(b)
        pr = torch.stack(pr); rest[(d, s)] = [round(float(x), 2) for x in pr[..., 3].mean(0)]
        for h in (0, 1):
            m = pr[h::2].mean(0)
            for k in range(M): print('S 0', k // C, k % C, DAYS.index(d) + 1, s, h, *[int(round(1000 * float(x))) for x in m[k, :3]], 1000, 1000, 1000, *[int(x) if s == 0 and h == 0 else 0 for x in plays[k]])
for k in range(M): print('S 0', k // C, k % C, 0, 0, 0, 0, 0, 0, 1000, 1000, 1000, 0, 0, 0); print('S 0', k // C, k % C, 0, 0, 1, 0, 0, 0, 1000, 1000, 1000, 0, 0, 0)
for k, v in rest.items(): print('# day', k[0], 'state', k[1], 'rests', v, file=sys.stderr)
