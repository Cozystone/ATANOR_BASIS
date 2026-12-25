"""critic: infants that already lived in the many-rooms world, read with the repaired controls, by rule of the land.  Processor only.
   python infants.py N SEED FILE:GIFTS ..      N lives spread over all 18 kinds.  Rooms: the slow twin's (tmp/voyage/twin/lands.py); net: fast5/plain_5.py.  In every condition the belly is put back to .5 at every door.
   plain | hands (everything but the notebook of the hands forgotten at the doors) | doors (all forgotten) | newlaw (nothing forgotten; hands stay, sign, worth and taste drawn anew at every door)"""
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '6'); sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / 'twin'))
import torch
torch.set_num_threads(6)
from lands import WV, NEVER, NURSERY, name, DEV, K, A
sys.path.insert(0, str(NURSERY / 'fast5')); import plain_5 as J
torch.set_num_threads(6)
assert not torch.cuda.is_available()
class WVH(WV):
    stay = False      # hands stay when the land is drawn anew
    def draw_land(s, g):
        q, wire, taste = super().draw_land(g)
        if s.stay and g is not s.g: q, wire = q // 2 * 2 + s.q % 2, s.wire
        return q, wire, taste
@torch.no_grad()
def live(p, opts, n, seed, how):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WVH(n, g, True, only=list(range(18)), lawless=how == 'newlaw'); w.stay = True; q0 = w.q.clone(); st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); wrong = []; V = lambda x: x.view(1, n, *x.shape[1:]).float(); rest = []
    for t in range(128):
        w.sense(); w.store = torch.where(w.door, .5, w.store)
        if how in ('hands', 'doors'):
            new = J.fresh(1, n, opts=opts); d = w.door.view(1, n); new = new[:3] + ((st[3],) if how == 'hands' else (new[3],)); st = tuple(torch.where(d.view(1, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(w.door[:, None], 0., felt)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]; wrong.append(~ok); rest.append(e == K)
    x = torch.stack(wrong, 1).view(n, 16, 8).float(); return x.sum(2), x[:, :, 0], q0, torch.stack(rest, 1).view(n, 16, 8).float()
G6 = (('thing', (0, 1)), ('thing+sign', (2, 3, 4, 5)), ('place', (6, 7)), ('place+sign', (8, 9, 10, 11)), ('taste', (12, 13)), ('taste+sign', (14, 15, 16, 17)), ('never lived, not taste', (3, 4, 7, 8)), ('never lived, taste', (12, 17)), ('all 18', tuple(range(18))))
def pm(x): return f'{float(x.mean()):5.2f}+-{float(x.std() / len(x) ** .5):.2f}'
if __name__ == '__main__':
    n, seed = int(sys.argv[1]), int(sys.argv[2])
    for a in sys.argv[3:]:
        f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; t0 = time.time(); p = J.load([f]); hows = ('plain', 'hands', 'newlaw') if int(gifts) & 1 else ('plain', 'doors', 'newlaw'); R = {h: live(p, int(gifts), n, seed, h) for h in hows}; q = R['plain'][2]; b = 'hands' if int(gifts) & 1 else 'doors'
        print(f'\n== {os.path.basename(f)[:-3]} gifts {gifts}, {n} lives, belly .5 at every door'); [print(f'  W(k) {h:7s}', ' '.join('%.2f' % float(v) for v in R[h][0].mean(0)), '| F', ' '.join('%.2f' % float(v) for v in R[h][1].mean(0)[[0, 1, 2, 3, 7, 11, 15]]), f'| rests at first look {float(R[h][3][:, :, 0].mean()):.2f}, all looks {float(R[h][3].mean()):.2f}') for h in hows]
        print(f'  {"":24s} {"W(1)":>11s} {"W(2-4)":>11s} {"W(9-16)":>11s} | 9-16 {b:6s} {"gain":>11s} {"gain 2-4":>11s} | F(9-16)')
        for nm, ks in G6:
            m = torch.isin(q, torch.tensor(ks)); P_, C_ = R['plain'][0][m], R[b][0][m]; late = lambda x: x[:, 8:].mean(1); mid = lambda x: x[:, 1:4].mean(1); print(f'  {nm:24s} {pm(P_[:, 0])} {pm(mid(P_))} {pm(late(P_))} | {pm(late(C_))} {pm(late(C_) - late(P_))} {pm(mid(C_) - mid(P_))} | {float(R["plain"][1][m][:, 8:].mean()):.3f}')
        L_ = R['newlaw'][0]; print(f'  law new at every door, hands stay: rooms 9-16 {pm(L_[:, 8:].mean(1))}, less plain {pm(L_[:, 8:].mean(1) - R["plain"][0][:, 8:].mean(1))} | rooms 2-4 {pm(L_[:, 1:4].mean(1))} | room 1 {pm(L_[:, 0])}   ({time.time() - t0:.0f} s)', flush=True)
