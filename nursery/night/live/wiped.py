"""Copies after days of living: whole, and with the memory wiped at every look (what a mere habit would give).  python night/live/wiped.py SHEET N KINDS night/live/TAG/dN.pt@copy ..   ('-' = the brain of day 0)"""
import sys, os; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y
torch.cuda.set_per_process_memory_fraction(2.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E = Y.E; OP = 1901858568; SHEET, N, KN = int(ARG[0]), int(ARG[1]), ARG[2]
for f in ARG[3:]:
    path, _, m = f.partition('@'); p = E.named(E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'])) if f == '-' else {k: v[None].to(Y.DEV) for k, v in torch.load(path, map_location='cpu', weights_only=False)[int(m)].items()}
    r, w = (Y.lives(p, [(k, N) for k in KN], OP, SHEET, True, reset=q, floors=(.2,)) for q in (False, True)); print(f[-28:].ljust(30), '  '.join(f'{k} {float(r[k][0][0]):.3f} (wiped at every look {float(w[k][0][0]):.3f})' for k in KN), flush=True)
