"""belly.py: how much does the height of the belly at the door weigh?  Memory wiped wholly at every door, the belly put to a given height at every door (from the second room on; the first room starts at that height too). Nothing else differs between the columns.
   python belly.py LIVES FILE:GIFTS .."""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from exam import J, live, by_room, pm
n = int(sys.argv[1]); H = ('.2', '.35', '.5', '.65', '.8', '1.')
print(f'W, mean of all 16 rooms, memory wiped at the doors, {n} lives, six kinds never lived; belly at every door:', ' | '.join(f'{h:>12s}' for h in H))
for a in sys.argv[2:]:
    f, gifts = a.rsplit(':', 1); assert 'g3u' not in f; p = J.load([f]); print(f'  {os.path.basename(f)[:-3]:26s}', ' ' * 74, ' | '.join(f"{pm(by_room(live(p, int(gifts), n, 9, 'doors, belly ' + h)[0])[0].mean(1)):>12s}" for h in H), flush=True)
w = lambda s: 1 - (1 - s) ** 2; f = lambda s, d: (w(min(1, max(.2, s + d - .05))) - w(s)) * 10
print('what is felt (x 10, as the infant gets it) after a right act / a rest / a wrong place, belly before it:', ' | '.join(f'{h}: {f(float(h), .15):+.2f} / {f(float(h), 0):+.2f} / {f(float(h), -.075):+.2f}' for h in H))
