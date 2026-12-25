"""price_check.py: the reasoner of tmp/voyage/price2.py (written with a world of its own) lives in lands.WV instead. If both worlds follow the same rules its errors must come out as on the sheet: 2.5 of 8 in room 1 and about 1.2 later; 2.5 throughout if it forgets everything at the doors; 1.1 if told the land.
   python price_check.py LIVES DIRECTIONS"""
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.environ.setdefault('OMP_NUM_THREADS', '6'); sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import torch
from lands import WV, NEVER, name, DEV
n, B = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(6); keep, torch.set_num_threads = torch.set_num_threads, lambda k: None      # price2 asks for ten threads on import; six is the limit here
sys.argv = ['price2', str(n), '16', '8', str(B)]; sys.path.insert(0, str(HERE.parent)); import price2 as P2; torch.set_num_threads = keep; assert torch.get_num_threads() == 6
gen = lambda s: torch.Generator(device=DEV).manual_seed(s)
class Through:      # lands.WV seen through the door price2 knows
    def __init__(s, n, seed, only): s.w = WV(n, gen(seed), True, only=only); s.i, s.g, s.begun = s.w.i, gen(seed + 1), False
    def door(s): s.due = True
    def sense(s): s.w.t += s.begun; s.begun = True; s.w.sense(); assert bool(s.w.door.all()) == s.due; s.due = False
    def state(s, sign): return torch.where(sign == 1, s.w.lampnow.long(), torch.where(sign == 2, s.w.bellnow.long(), 0))
    o, look, wire, best, sign, read, dir = (property(lambda s, k=k: getattr(s.w, k)) for k in ('o', 'look', 'wire', 'best', 'sign', 'follows', 'taste'))
f = lambda w: ' '.join('%.2f' % float(x) for x in w.sum(1))
for title, only in (('all 18 kinds, as in price2', list(range(18))), ('the six never lived (its prior still allows all 18)', list(NEVER))):
    print(f'{title}: wrong acts of 8 in rooms 1..16, {n} lives, {B} directions kept in mind; one chance error of a number about {(2.5 / n) ** .5:.2f}')
    for nm, kw in (('told the land at birth', dict(told=True)), ('learns the land', {}), ('forgets all at every door', dict(rule=False, hands=False))):
        t = time.time(); mine = P2.sage(Through(n, 1, only), n, **kw); line = f'  {nm:26s} in WV     {f(mine)} | W(9..16) {float(mine[8:].sum(1).mean()):.2f}'; print(line, flush=True)
        if only[0] == 0: his = P2.sage(P2.Land(n, 1), n, **kw); print(f'  {"":26s} in price2 {f(his)} | W(9..16) {float(his[8:].sum(1).mean()):.2f}', f'({time.time() - t:.0f} s)', flush=True)
