"""Does a copy that has lived days in other rooms still hold the names it is taught at home?  (asked for by the maker, 12-30: a brain that forgets a name in five minutes may not go into the home child)
Copies of the home child's saved life, the lead's visit of 01:00 lived again (24 moves, 12 true names), then nobody comes; true calls after 0, 290 and 1490 looks.  The SECOND call is read: went to the named / to the other.  (The first call is right half the time without knowing any name.)
python night/live/names_kept.py N LIFE WHAT..      WHAT = a brain of out/snap, or night/live/TAG/dN.pt@copy"""
import sys, os; A_ = sys.argv[1:]; sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'maker')]; sys.argv = ['x'] + A_[:2]
import move as Mv, torch, time; from move import Home, J, N, P, first, memory, DEV
from move3 import visit
z = torch.load(A_[1], map_location='cpu', weights_only=False); b = first(z); print(time.strftime('%F %H:%M'), 'copies of the life', N, '| second true call: to the named / to the other thing', flush=True)
def ask(body, mind):
    h = Home(body, [mind], 31); out = []
    for _ in range(8): h.look()
    for _ in range(2):
        f = h.food(); k = h.other(); h.feed(k); m = h.look(k); out = [(m == k).float().mean().item(), ((m != k) & (m != f) & (m >= 0)).float().mean().item()]
        for _ in range(3): h.look()
    return '%.2f/%.2f' % tuple(out)
for f in A_[2:]:
    path, _, m = f.partition('@'); P[f] = {k: v[None].to(DEV) for k, v in torch.load(path, map_location='cpu', weights_only=False)[int(m)].items()} if m else J.load([f'out/snap/{f}.pt'])
    h = Home(b, [(f, memory(z, 'own'))], 78); visit(h); t, out = 0, []
    for T in (0, 290, 1490): h.alone(T - t); t = T; out.append(ask(h.body(), tuple(h.minds[0])))
    print(f'{f[-44:]:46s} at once {out[0]} | after 5 minutes {out[1]} | after 25 minutes {out[2]}', flush=True); del P[f]
