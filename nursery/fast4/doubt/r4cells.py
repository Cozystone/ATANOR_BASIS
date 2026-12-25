"""R4 at flips after bad luck as the lowest of its four cells: reflex, the patient bit, and four practice infants"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
RR = importlib.import_module('cheat_R'); N, SEED = int(argv[1]), int(argv[2])
for k, m in (('flips with the lamp', RR.Flip), ('patient bit (2)', RR.Bit), ('patient bit (3)', RR.mk(RR.Bit, twice=3)), *[(f'practice infant {b}', infant(b)) for b in (4272, 4278, 4281, 4286)]): u = RR.unlucky(m, N, SEED); print(f"{k:24s} lowest of four {min(u['four'][0]):.2f} {u['four'][0]} | asked {u['asked'][0]}", flush=True)
