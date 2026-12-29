import os, sys, inspect
os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.chdir('WORK/nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, roomX, room8n, roomR, roomN, roomL, roomT, roomF, roomO, roomE_field, roomE_craft
WZ = I.WORLDS['c'].__mro__[1]; print(inspect.getsource(WZ)[:9000])
for k in 'c7k':
    f = I.WORLDS[k].start; print(k, 'setting:', [c.cell_contents for c in (f.__closure__ or ())])
