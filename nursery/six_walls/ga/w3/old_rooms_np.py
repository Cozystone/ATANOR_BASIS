"""old_rooms_np.py (ga, 12-30 08:20): two rooms of the old kind in numpy, new looks and new parts in every life, for a quick word on 'did the night hurt what she could do as a child'.  Not the exam (that is torch's, over all her childhood) ; only a look before asking for it.
   still   three things she has never seen, one feeds, one gives nothing, one hurts, another order of places at every look          moves   the same, and what feeds goes over to another thing at one touch in eight
   -> share of looks from the 20th on at which the thing she leans to most (rest left out) is the one that feeds ; and how much she touches when her belly is full"""
import numpy as np, npgrad as G
f32 = np.float32
def lives(port, P, n=64, T=64, seed=0, moves=0., drain=.05):
    rs = np.random.RandomState(seed); G.wear(port, P); beat, soft = port['beat'], lambda x: (lambda e: e / e.sum(-1, keepdims=True))(np.exp(x - x.max(-1, keepdims=True))); c = rs.rand(n, 3, 3); base = port['eye'](c / np.maximum(c.max(2, keepdims=True), 1e-3)); role = rs.rand(n, 3).argsort(1); PAY = np.array([.3, 0., -.1], f32); i = np.arange(n); st = port['fresh'](n); felt, store = np.zeros((n, 17), f32), np.full(n, .5, f32); E4 = np.eye(4, dtype=f32); right = np.zeros(T); full = [0., 0.]
    for t in range(T):
        o = rs.rand(n, 3).argsort(1); look = base[i[:, None], o]; lg, st = beat(look, store, np.zeros((n, 8), f32), felt, st); pr = soft(lg); ro = role[i[:, None], o]; right[t] = (ro[i, lg[:, :3].argmax(1)] == 0).mean(); fl = store > .9; full[0] += pr[fl, :3].sum(); full[1] += fl.sum(); a = np.minimum((pr.cumsum(1) < rs.rand(n, 1)).sum(1), 3); hit = a < 3; j = np.minimum(a, 2); dv = np.where(hit, PAY[ro[i, j]], 0.).astype(f32); store = np.clip(store + dv - drain, .2, 1.).astype(f32); felt = np.concatenate([np.where(hit[:, None], look[i, j], 0.), E4[a], E4[a], dv[:, None] * 10], 1).astype(f32)
        if moves: mv = hit & (rs.rand(n) < moves); role = np.where(mv[:, None], (role + 1 + rs.randint(0, 2, n)[:, None]) % 3, role)
        else: rs.rand(n), rs.randint(0, 2, n)
    return right[20:].mean(), full[0] / max(full[1], 1)
def word(port, Ps, seeds=(1, 2)):      # Ps: a list of sets of links -> mean over them
    a = np.array([[lives(port, P, seed=s, moves=m) for s in seeds for m in (0., .125)] for P in Ps]); r = a.reshape(len(Ps), len(seeds), 2, 2).mean(1); return r      # sets x (still, moves) x (right, touches when full)
if __name__ == '__main__':
    import sys; sys.stdout.reconfigure(encoding='utf-8')
    for b in (None, '4283', '4284', '4285'): port = G.brain(b); r = word(port, [dict(port['P'])], (1, 2, 3, 4))[0]; print(b or 'home', 'still %.3f moves %.3f | touches when full %.2f %.2f' % (r[0, 0], r[1, 0], r[0, 1], r[1, 1]))
