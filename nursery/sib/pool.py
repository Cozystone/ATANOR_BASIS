"""Who among the siblings is best in which room (12-29): every kept brain of births 4283..4286 of the same make sits all sixteen childhood rooms on one practice sheet, exam form, belly held at .2.
python sib/pool.py LIVES SHEET LINE:uN [LINE:uN ..]     -> sib/pool.json   right share, the same brain wiped at every look, their difference; order of births 4283 4284 4285 4286"""
import sys, json; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.']; sys.argv = ['x', '-']
import torch, plain_5 as J, anyroom as Y
N, SHEET = int(ARG[0]), int(ARG[1]); OP = 1901858568; ROOMS = 'yIL892ADGHKNPRJm'; out = {}
with torch.no_grad():
    for ln in ARG[2:]:
        name, u = ln.split(':'); F = [f'out/snap/{name}_{s}_{u}.pt' for s in (4283, 4284, 4285, 4286)]; p = J.load(F); pl = [(k, N) for k in ROOMS]
        a, w = Y.lives(p, pl, OP, SHEET, True, floors=(.2,)), Y.lives(p, pl, OP, SHEET, True, reset=True, floors=(.2,))
        out[ln] = {k: [[round(float(a[k][0][m]), 3), round(float(w[k][0][m]), 3)] for m in range(4)] for k in ROOMS}
        for m in range(4): print(f'{ln:32s} {4283 + m}', ' '.join(f'{k} {out[ln][k][m][0]:.2f}' for k in ROOMS), flush=True)
json.dump(out, open('sib/pool.json', 'w'))
