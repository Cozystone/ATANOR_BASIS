"""critic: is what an infant carries through the doors only its hands?  Every one of the 18 kinds, belly .5 at every door: rooms 9-16 plain | wiped at the doors (all, or all but the notebook) | law new at every door, hands stay (scored by the kind that holds in that room).
   python hands_split.py N SEED FILE:GIFTS .."""
import sys; from infants import *
@torch.no_grad()
def live2(p, opts, n, seed, how):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WVH(n, g, True, only=list(range(18)), lawless=how == 'newlaw'); w.stay = True; st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); wrong, qs, strt = [], [], (w.wire == torch.arange(4)).all(1); V = lambda x: x.view(1, n, *x.shape[1:]).float()
    for t in range(128):
        w.sense(); w.store = torch.where(w.door, .5, w.store)
        if t % 8 == 0: qs.append(w.q.clone())
        if how in ('hands', 'doors'):
            new = J.fresh(1, n, opts=opts); d = w.door.view(1, n); new = new[:3] + ((st[3],) if how == 'hands' else (new[3],)); st = tuple(torch.where(d.view(1, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(w.door[:, None], 0., felt)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]; wrong.append(~ok)
    return torch.stack(wrong, 1).view(n, 16, 8).float().sum(2), torch.stack(qs, 1), strt
n, seed = int(sys.argv[1]), int(sys.argv[2]); tot = {}
for a in sys.argv[3:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p = J.load([f]); b = 'hands' if int(gifts) & 1 else 'doors'; R = {h: live2(p, int(gifts), n, seed, h) for h in ('plain', b, 'newlaw')}; print(f'\n== {os.path.basename(f)[:-3]} {gifts}  {n} lives  | W(1) | 2-4 | 9-16 plain | 9-16 {b} | 9-16 new law || gain over {b}, over new law')
    def cell(h, m, a_, b_): W_, q_, s_ = R[h]; z = m(q_, s_)[:, a_:b_]; v = W_[:, a_:b_][z]; return float(v.mean()), float(v.std() / len(v) ** .5)
    S, C = lambda q, s: s[:, None].expand_as(q), lambda q, s: ~s[:, None].expand_as(q)
    for hn, H_ in (('straight', S), ('crossed', C)):
        for rn, rs in (('thing', (0,)), ('thing+sign', (1, 2)), ('place', (3,)), ('place+sign', (4, 5)), ('taste', (6,)), ('taste+sign', (7, 8)), ('all rules', tuple(range(9)))):
            m = lambda q, s: H_(q, s) & torch.isin(q // 2, torch.tensor(rs)); c = [cell('plain', m, 0, 1), cell('plain', m, 1, 4), cell('plain', m, 8, 16), cell(b, m, 8, 16), cell('newlaw', m, 8, 16)]; print(f'  {hn:9s}{rn:11s}', ' '.join('%.2f+-%.2f' % x for x in c), f'|| {c[3][0] - c[2][0]:+.2f} {c[4][0] - c[2][0]:+.2f}', flush=True)
