"""sit_check.py: (1) the same lives run by plain_5.sit itself (its L put to 128, the room entered as 'lands') and by exam.live must give the same share of right acts, to the last bit; (2) nothing but the belly passes a door when the memory is wiped there: with the belly back to .5 every room is like the first.
   python sit_check.py LIVES FILE:GIFTS .."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, math, exam as X
from exam import J, live, by_room
n = int(sys.argv[1]); J.L = 128; print('plain_5.sit with L =', J.L)
for a in sys.argv[2:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p, o = J.load([f]), int(gifts); print(os.path.basename(f)[:-3], 'gifts', o)
    for how, wipe in (('plain', False), ('every look, echo', True)):
        theirs = float(J.sit(p, 'lands', n, 7, o, wipe=wipe, fed=True)[0]); wrong = live(p, o, n, 7, how)[0]; mine = 1 - float(wrong.double().mean()); print(f'  {how:18s} right share: plain_5.sit {theirs:.7f}, exam.live {mine:.7f}, difference {theirs - mine:+.1e}', 'same' if abs(theirs - mine) < 1e-6 else 'NOT THE SAME !!!!')
    for how in ('doors', 'doors, belly .5', 'plain, belly .5'):
        W, F = by_room(live(p, o, n, 7, how)[0]); m, e = W.mean(0), W.std(0) / n ** .5; later = W[:, 1:]; d = later.mean(1) - W[:, 0]; chi = float((((m - m.mean()) / e) ** 2).sum()); print(f'  {how:18s} W(1) {float(m[0]):.3f}, mean W(2..16) {float(later.mean()):.3f}, difference {float(d.mean()):+.3f} +-{float(d.std() / n ** .5):.3f}; W(k)', ' '.join(f'{x:.2f}' for x in m.tolist()), f'; all sixteen alike? chi2 {chi:.0f} on 15')
