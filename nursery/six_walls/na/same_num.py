"""LETNUM (one line in the environment) against the same numbers carried by the brain, and against no letting go: the same acts?  GIFTDIR=pair_one PAIRS=1 SHEETS=16 CPU=1 python same_num.py BRAIN"""
import os, sys; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; B_ = sys.argv[1]; sys.argv = ['x', '-']; import gift, torch, math, plain_5 as J, infant2 as I, roomLot as RL; torch.set_num_threads(4)
def live(num, own, K_=3, n=40):
    J.LETNUM = num; p = J.load([B_]); p['bank.trust'][:, 0] = math.log(.3)
    if own: p['pair.let'] = torch.tensor([[0., 0., 1 / 64, own[0], *own, 1., 0.]])
    st = J.fresh(1, n, opts=gift.OP); felt = torch.zeros(n, 17); acts = []; tr = []
    with torch.no_grad():
        for v in range(K_):
            w = RL.Lot(n, torch.Generator().manual_seed(100 + v), False, ('SC', 'SP', 'CP')[v]) if False else I.WORLDS['A'](n, torch.Generator().manual_seed(100 + v), False); w.floor, w.harm = .2, 1.
            for t in range(64):
                w.sense(); f = lambda x: x.float() if torch.is_tensor(x) else torch.zeros(n); snd = w.sound.float() if torch.is_tensor(w.sound) else torch.zeros(n, 8); lk = w.look.float().clone(); lg, _, _, st = J.beat(p, lk[None], w.store[None].float(), f(w.lamp)[None], snd[None], felt[None], st, gift.OP); a = lg.reshape(n, 4).argmax(1); al = w.alive.float().clone(); r, e, *_ = w.step(a); felt = J.felt_of(lk, e, a, (w.savour if hasattr(w, 'savour') else r).float(), al); acts.append(a); tr.append(J.trusted(st)[..., -1].reshape(n))
    return torch.stack(acts), torch.stack(tr)
N = [1.33, .23, .836]; a, ta = live(N, None); b, tb = live([], N); c, tc = live([], None); print('LETNUM = carried by the brain: same acts', bool((a == b).all()), 'same letting go', float((ta - tb).abs().max()), '| without: other acts at', '%.3f' % float((a != c).float().mean()), 'of the looks | let go at', '%.3f' % float((ta < .5).float().mean()), 'of the looks | width of trusted', J.trusted(J.fresh(1, 1, opts=gift.OP)).shape)
