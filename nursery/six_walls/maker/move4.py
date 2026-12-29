"""seat maker, 12-30, fourth part: at which step of the youngest's line did the hold on names get lost?  Every brain is one of 4286's own (same birth).  Each takes the home's saved memory, lives the same visit (24 moves, 12 of them with the true name), then nobody comes for 290 looks.
python maker/move4.py N LIFE BRAIN.."""
import sys, os; A_ = sys.argv[1:]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; sys.argv = ['x'] + A_[:2]
import move as Mv, torch, time; from move import Home, J, N, P, first, memory, calls, mean
from move3 import visit
z = torch.load(A_[1], map_location='cpu', weights_only=False); b = first(z); print(time.strftime('%F %H:%M:%S'), 'copies', N, '| true calls: 1st, 2nd, first 14', flush=True)
for f in A_[2:]:
    P[f] = J.load([f'out/snap/{f}.pt']); h = Home(b, [(f, memory(z, 'own'))], 78); visit(h); out = []
    for T in (0, 290):
        h.alone(T); a, _, _ = calls(Home(h.body(), [tuple(h.minds[0])], 31), 'tells', 14); out.append((a[0], a[1], mean(a)))
    print(f'{f:44s} right after the visit {out[0][0]:.2f} {out[0][1]:.2f} {out[0][2]:.2f} | after 290 quiet looks {out[1][0]:.2f} {out[1][1]:.2f} {out[1][2]:.2f}', flush=True); del P[f]
print(time.strftime('%H:%M:%S'))
