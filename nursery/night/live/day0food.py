"""Day 0 of brains in given kinds with na's new way of listening (12-30 03:58): whole, and with the memory wiped at every look; nothing learnt.   python night/live/day0food.py SHEET N KINDS FILE..      OLD=1: the old way of listening beside it"""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; sys.path.append('../na_check'); import gift
import torch, numpy as np, anyroom as Y
torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E = Y.E; CH = 'yIL892ADGHKNPRJm'; SHEET, N, KN = int(ARG[0]), int(ARG[1]), ARG[2]
for f in ARG[3:]:
    for way, OP in (('new', gift.OP), ('old', 1901858568))[:2 if os.environ.get('OLD') else 1]:
        th = E.load([f]); 
        if way == 'new': th[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
        p = E.named(th); r = Y.lives(p, [(k, 150) for k in CH] + [(k, N) for k in KN], OP, SHEET, True, floors=(.2,)); w = Y.lives(p, [(k, N) for k in KN], OP, SHEET, True, reset=True, floors=(.2,))
        print(os.path.basename(f)[-14:-3].ljust(12), way, 'childhood %.3f' % (sum(float(r[k][0][0]) for k in CH) / 16), '|', '  '.join(f'{k} {float(r[k][0][0]):.3f} (wiped {float(w[k][0][0]):.2f})' for k in KN), flush=True)
