"""The light copy of the board (mouth/port2.py, by the seat of speech) with voices of three folded onto few cells (12-30 06:45, seat na).   Patches named LPS~64: the product of look, place and sound laid by lot, with signs by lot, onto 64 cells.   use: port = port3(load(), 'L P LL .. LPS~64 ..', awake=1)"""
import sys, os, math, numpy as np; S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); SRC = open(S_ + 'mouth/port2.py', encoding='utf-8').read().split("\nif __name__ == '__main__'")[0]
def R(a, b):
    global SRC; assert SRC.count(a) == 1, (SRC.count(a), a[:80]); SRC = SRC.replace(a, b)
R("PC = [math.prod(NUM[c] for c in x) for x in PAT]", "PC = [NC(x) for x in PAT]")
R("""        for x in PAT:
            u = f[x[0]]
            for c in x[1:]: u = (u[..., :, None] * f[c][..., None, :]).reshape(*u.shape[:-1], -1)
            out.append(u)""", """        for y in PAT:
            x, _, w_ = y.partition('~'); u = f[x[0]]
            for c in x[1:]: u = (u[..., :, None] * f[c][..., None, :]).reshape(*u.shape[:-1], -1)
            out.append(fold(y, u) if w_ else u)""")
R("for c in y), start=one) for y in PAT", "for c in y.partition('~')[0]), start=one) for y in PAT")
R("def load_port():", """NC = lambda y: int(y.split('~')[1]) if '~' in y else math.prod(NUM[c] for c in y); FOLDS = {}
def fold(y, u):
    if y not in FOLDS: x, _, w_ = y.partition('~'); tot = math.prod(NUM[c] for c in x); q = np.random.RandomState(sum(ord(c) * 31 ** i for i, c in enumerate(y)) % 2 ** 31); F_ = np.zeros((tot, int(w_)), f32); F_[np.arange(tot), q.randint(0, int(w_), tot)] = q.randint(0, 2, tot) * 2 - 1; FOLDS[y] = F_
    v = u @ FOLDS[y]; return (v * np.sqrt(((u * u).sum(-1, keepdims=True) + 1e-9) / ((v * v).sum(-1, keepdims=True) + 1e-9))).astype(f32)
def load_port():""")
exec(compile(SRC, 'port3', 'exec')); import ptnp
TEN = 'L P LL LP LA LS PA PS LE PE'; THREES = 'LPA LPS LPE LAS LAE LSE PAS PAE PSE ASE LLP LLA LLS'.split()
def brain(seed, patches, **k): p = port2(load_port(), patches, **k); p['give'](ptnp.load(S_ + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{seed}_u300.pt')); return p
