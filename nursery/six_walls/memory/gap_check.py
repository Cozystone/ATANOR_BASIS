"""gap_check.py WITNESS   (seat 기억, 12-30 08:38) ; processor only.  The first two spans of a witness were lived with the links of birth: gone through again from the memory at their head, every look must have the chance it had.  Where is it not so?"""
import sys, os; ARG = sys.argv[1:]; S = 'WORK/'; os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1'); [os.environ.setdefault(k, v) for k, v in dict(FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836').items()]; os.chdir(S + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path.append('../na_check'); sys.argv = ['x', '-']
import gift, torch, numpy as np, plain_5 as J, anyroom as Y, infant2 as I
torch.set_num_threads(3); torch.set_grad_enabled(False); OP, A = gift.OP, I.A; W = torch.load(ARG[0], map_location='cpu', weights_only=False); base = J.load(['out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt']); base['bank.trust'][:, 0] = float(np.log(.3)); p = {k: v.float() for k, v in base.items()}
def living(z):
    m, n = z['h'].shape[:2]; st = list(J.fresh(m, n, opts=OP)); o = J.O1 + J.GV; st[0], st[1], st[4], st[6] = z['h'], torch.cat([z['S'], z['S2']], 2), z['bank'], z['leads'].view(m, n, A, A); last = st[2].clone(); last[..., 24:25], last[..., 25:33] = z['lamp'], z['sound']; st[2] = last; a5 = st[5].clone(); a5[..., o:o + 8] = z['echo']; a5[..., o + 8:o + 8 + z['board'][0, 0].numel()] = z['board'].flatten(2); st[5] = a5; return tuple(st)
n_ = 0
for w in W:
    if w[0] != 'span' or n_ > 1: continue
    L, st_ = torch.from_numpy(w[1]), w[2]; n_ += 1; T = L.shape[1]; per = T // len(st_); print('span', n_, 'looks', T, 'memories', len(st_))
    for j, z in enumerate(st_):
        q = L[:, j * per:(j + 1) * per]; X, a, lp, room = q[..., :51], q[..., 51].long(), q[..., 54], q[..., 55]; FT, PL = q[..., 59:q.shape[-1] - 8], q[..., -8:-4]; st = living({k: v.cpu() for k, v in z.items()}); was = J.as_one, J.let_go; gap, own = [], []
        for t in range(per):
            f5 = FT[:, t][:, None]; J.as_one = lambda p_, Lr, Fe: (f5[..., :J.GV], was[0](p_, Lr, Fe)[1]); J.let_go = lambda p_, Fe, Pd, felt, did, late, *aw: (f5[..., J.GV:J.GV + 1], late); x = X[:, t][:, None]
            lg, v, fo, st = J.beat(p, x[..., :24].reshape(1, 1, 3, 8), x[..., 32], x[..., 33], x[..., 24:32], x[..., 34:51], st, OP); now = (lg.reshape(1, A) + PL[:, t]).log_softmax(1); gap.append(float(now[0, a[0, t]] - lp[0, t])); own.append(float(PL[0, t].abs().max()))
        J.as_one, J.let_go = was; g, o = torch.tensor(gap), torch.tensor(own); big = (g.abs() > .01).nonzero()[:, 0].tolist(); print(f'  memory {j}: rooms', ''.join(chr(int(room[0, k])) for k in range(0, per, 64)), '| largest gap %.4f' % float(g.abs().max()), '| looks beyond .01:', len(big), [(k, round(float(g[k]), 3), round(float(o[k]), 1)) for k in big[:12]])
