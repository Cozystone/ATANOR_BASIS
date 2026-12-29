"""Day 0 of several brains in given kinds (whole, and with memory wiped at every look), nothing learnt.  python night/live/day0.py SHEET N KINDS FILE.."""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E = Y.E; OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; SHEET, N, KN = int(ARG[0]), int(ARG[1]), ARG[2]
for f in ARG[3:]:
    p = E.named(E.load([f])); r = Y.lives(p, [(k, 150) for k in CH] + [(k, N) for k in KN], OP, SHEET, True, floors=(.2,)); w = Y.lives(p, [(k, N) for k in KN], OP, SHEET, True, reset=True, floors=(.2,))
    print(os.path.basename(f)[:44].ljust(46), 'childhood %.3f' % (sum(float(r[k][0][0]) for k in CH) / 16), '|', '  '.join(f'{k} {float(r[k][0][0]):.2f} (wiped {float(w[k][0][0]):.2f})' for k in KN), '|', ' '.join(f'{k} {float(r[k][0][0]):.2f}' for k in CH), flush=True)
