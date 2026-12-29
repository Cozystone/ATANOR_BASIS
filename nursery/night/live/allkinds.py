"""How the taught youngest stands, with nothing in memory, in every kind of room that exists (12-30): to pick kinds it never lived for choosing settings, apart from the two (z, l) kept for the test itself.   python night/live/allkinds.py FILE"""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
torch.cuda.set_per_process_memory_fraction(4 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, I, DEV = Y.E, Y.J, Y.I, Y.DEV
CHILD = 'yIL892ADGHKNPRJm'; ks = [k for k in I.WORLDS if k not in 'CES' and len(k) == 1]; print(len(I.WORLDS), ''.join(sorted(map(str, I.WORLDS))))
th = E.load(ARG)
for k in sorted(ks):
    try:
        with torch.no_grad(): a = Y.lives(E.named(th), [(k, 400)], 1901858568, 777001, True, floors=(.2,))
        print('child' if k in CHILD else 'new  ', k, ' '.join('%.2f' % float(v) for v in a[k][0]), flush=True)
    except Exception as e: print('fail ', k, type(e).__name__, str(e)[:100], flush=True)
