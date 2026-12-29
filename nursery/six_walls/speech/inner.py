"""The child's own brain step, unchanged, which also lets us read what her memories answer about each thing (q: first sheet, q2: second sheet, qb: joined bank; each 12 numbers a thing) and her thought h."""
import os, sys, types
NURSERY = 'WORK/nursery'; os.chdir(NURSERY); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'body']; _a, sys.argv = sys.argv, ['x', '-']
import torch, plain_5 as J
def brain_step():
    src = open('fast9/plain_5.py', encoding='utf-8').read(); old = "    return w, lin(p, 'val', h)[..., 0], o[..., 1], (hm,"; assert src.count(old) == 1
    src = src.replace(old, "    IN.update(q=q, q2=q2, qb=qb_ if opts & BANK else None, h=h)\n" + old); m = types.ModuleType('plain_5_inner'); m.__dict__.update(IN={}, __file__=os.path.abspath('fast9/plain_5.py')); exec(compile(src, 'plain_5_inner', 'exec'), m.__dict__); return m
B = brain_step(); sys.argv = _a; OP = 1901858568
