"""room R's four lamp cases, birth by birth.   PYTHONUTF8=1 python tmp/r4.py N SEED FILE:GIFTS .."""
import sys, os; sys.path.insert(0, 'fast4'); ARGS = sys.argv[1:]; sys.argv = ['x', ARGS[0], ARGS[1], '0', 'none']
import torch, strict as S
from strict import *
n, sheet = int(ARGS[0]), int(ARGS[1])
for x in ARGS[2:]:
    f, op = x.rsplit(':', 1); S.op = int(op); th = load([f]); X, a, al, ok, pr = [z[0] if z.dim() > 1 and len(z) == 1 else z for z in lives(th, 'R', n, sheet)[:5]]; r4 = room_R4(X, ok, pr, lives(th, 'R', n, sheet, ANSWER)[1][0])
    print(os.path.basename(f)[:-3], op, f"right {f_(ok, pr):.3f} | lamp on: rest {r4[0]:.2f} touch {r4[1]:.2f} | off: rest {r4[2]:.2f} touch {r4[3]:.2f} | lowest {min(r4):.2f}", flush=True)
