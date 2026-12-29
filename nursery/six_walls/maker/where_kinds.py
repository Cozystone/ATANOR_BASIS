import os, sys, inspect
os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
print('all kinds:', ''.join(sorted(k for k in I.WORLDS if len(k) == 1)))
for k in 'c7k':      # the three allowed for choosing; no other kind is printed
    c = I.WORLDS[k]; print(f'\n=== {k}: {c.__name__} in {os.path.basename(inspect.getsourcefile(c))}, made from', [b.__name__ for b in c.__mro__[1:-1]]); print(inspect.getsource(c)[:2600])
