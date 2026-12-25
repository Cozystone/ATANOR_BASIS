"""checker: the other side of cl/v_slowG.py: the stand-in of the fast engine, every infant with its own dice.
   python v_fastG.py N SEED ROOM OUT.json"""
import sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import json as js
N, SEED, room = int(argv[1]), int(argv[2]), argv[3]; out = {}
for b in range(4271, 4287): out[b] = right(infant(b), room, N, SEED + 37 * b); print(b, out[b], flush=True)
js.dump(out, open(argv[4], 'w'))
