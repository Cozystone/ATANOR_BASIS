"""full_belly.py BRAIN ROOM VISITS    (seat 기억, 12-30 07:50, for the lead's question: does a full belly leave her less to learn from?)   On the processor.  The same brain in the same kind of room (visits of 64 looks), nothing learnt:
  life    64 lives, uncut: memory and belly go on from visit to visit (every visit another room of the kind), floor .2 as in the flock
  door    the same number of visits, each from an empty memory and a belly of .5, floor .2 or 0 (as in the big portions of far.py)
  full    as 'door', but the belly begins at .95
For each: how full she is, how much of what is eaten finds no room, how far a touch moves wholeness, the spread of the surprise (gae .95 .95, as the lesson takes it), and how much of the lesson lies in the first, second .. eighth part of a visit"""
import os, sys, types, torch; S = 'WORK/'; os.chdir(S + 'nursery'); BR, ROOM, VIS = sys.argv[1], sys.argv[2], int(sys.argv[3]); assert not set(ROOM) & set('zc7jnqvCES'); os.environ.update(CPU='1', CUDA_VISIBLE_DEVICES='-1', FOOD='1', GIFTDIR='pair_three', PAIRS='1', SHEETS='16', MET='1', AWAKE='0', LETNUM='1.33,.23,.836'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += [S + 'na_check', S + 'life_home']; sys.argv = ['x', '-']
import gift, plain_5 as J, infant2 as I, importlib; torch.set_num_threads(3); torch.set_grad_enabled(False); OP = gift.OP
for m in ('roomsS', 'roomM', 'roomsQ', 'roomW', 'roomX', 'room8n', 'roomR', 'roomN', 'roomL', 'roomT', 'roomF', 'roomO', 'roomLot', 'roomTie'): importlib.import_module(m)
import one_child; p = {k: v.float() for k, v in J.load([BR]).items()}; N = 64
def gae(r, v, end):      # one life or one visit in a row: r, v looks x lives ; end: no value after the last look
    T = len(r); adv = torch.zeros_like(r); g = torch.zeros(r.shape[1])
    for t in reversed(range(T)): nx = v[t + 1] if t + 1 < T else (torch.zeros(r.shape[1]) if end else v[t]); d = r[t] + .95 * nx - v[t]; g = d + .95 * .95 * g; adv[t] = g
    return adv
def run(kind):
    g = torch.Generator().manual_seed(11); out = []; n = N if kind == 'life' else N; b = None; belly = torch.full((n,), .5)
    if kind == 'life': b = one_child.Being(J, OP, p, 1, n, 'cpu', 3)
    for v in range(VIS):
        if kind != 'life': b = one_child.Being(J, OP, p, 1, n, 'cpu', 100 + v); belly = torch.full((n,), .95 if kind == 'full' else .5)
        w = I.WORLDS[ROOM](n, g, False); w.floor = 0. if kind == 'door0' else .2; w.harm = 1.; w.store = belly.clone(); w.wide = 1; rows = []
        for t in range(64): L = b.look([(torch.arange(n), w)]); rows.append(torch.stack([L.belly, L.alive, L.r, L.sav, L.v, L.ok, L.pr, (L.a < 3).float()]))
        belly = w.store.float(); out.append(torch.stack(rows))      # looks x 8 x lives
    return out
print(BR[-13:-8], 'room', ROOM, VIS, 'visits of', N, 'lives'); f = lambda x: '%.2f' % float(x)
for kind in ('life', 'door', 'door0', 'full'):
    z = run(kind); z = z[VIS // 4:] if kind == 'life' else z; adv = torch.stack([gae(x[:, 2], x[:, 4], True) for x in z]); X = torch.stack(z); bl, al, r, sav, v, ok, pr, tch = X.permute(2, 0, 1, 3); m = al > 0; q = lambda a: float(a[m].mean()); ate = (sav > .01) & m; room_ = (1 - bl).clamp(max=1e9); waste = (sav - room_ - .05).clamp(min=0)[ate].sum() / sav[ate].sum(); sd = adv[m].std(); mu = adv[m].mean(); part = [float(((adv - mu) ** 2 * m)[:, i * 8:i * 8 + 8].sum() / ((adv - mu) ** 2 * m).sum()) for i in range(8)]
    pk = (pr > 0) & m; print(f"{kind:6s} belly {f(q(bl))} (under .6: {f(q((bl < .6).float()))}) | alive {f(al.mean())} | right {f(ok[pk].mean())} | food that finds no room {f(waste)} | wholeness moved by what feeds {'%+.3f' % float(r[ate].mean())} by what harms {'%+.3f' % float(r[(sav < -.01) & m].mean())} (as eaten {'%+.2f' % float(sav[ate].mean())} {'%+.2f' % float(sav[(sav < -.01) & m].mean())}) | spread of the surprise {f(sd)} | where in the visit the lesson lies", ' '.join(f(x) for x in part), flush=True)
