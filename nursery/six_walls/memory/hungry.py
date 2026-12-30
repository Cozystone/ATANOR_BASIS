"""hungry.py PROGRAM ARGS..    (seat 기억, 12-30 10:02 ; the lead's wish of 09:58)   Any of our rulers with ONE thing held by hand: what she FEELS of her belly is HUNGRY (.3) at every look ; the room, her true belly and all else go on as they go.
Why: with a full belly she rests, and is right to ; then "had she to pick" mixes how well she learns with how full she was.  Read it BESIDE the ruler as it is, never instead of it.
   from nursery:   HUNGRY=.3 python -B ../memory_seat/hungry.py night/calm/two_counts_any.py 515182 600 ㊀㊁ FILES        HUNGRY=.3 python -B ../memory_seat/hungry.py ../na_check/lived_on.py wp㊁ 250 515176 BIRTH FILE"""
import sys, os, runpy; PROG, ARG = sys.argv[1], sys.argv[2:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', 'night/strict']; sys.path.append('../na_check'); sys.argv = ['x', '-']
if os.environ.get('FOOD') == '1': import gift
if os.environ.get('CPU'): import own_cpu
import torch, plain_5 as J
H, beat_ = float(os.environ.get('HUNGRY', .3)), J.beat
def beat(p, look, store, *z, **k): return beat_(p, look, torch.full_like(store, H), *z, **k)
J.beat = beat; print(f'-- she feels her belly at {H} all the time (memory_seat/hungry.py)', flush=True); sys.argv = [PROG, *ARG]; runpy.run_path(PROG, run_name='__main__')
