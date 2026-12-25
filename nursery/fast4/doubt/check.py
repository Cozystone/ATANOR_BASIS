"""checks of my own copies.  (1) led.py's own led() on the slow net against my grain() at even showing, same seed; and the published L8;  (2) a being that knows both halves of every word gets every exam word right"""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
import json
G, H = importlib.import_module('cheat_G'), importlib.import_module('cheat_H'); N, SEED = int(argv[1]), int(argv[2])
z = {r['file'].split('_')[-2]: r for r in json.load(open(os.path.join(E.NUR, 'trial', 'hard4_tp_u600_7', 'lines.json')))}
for b in (4271, 4283):
    p = Pl.load([os.path.join(E.NUR, 'out', 'snap', f'tp_ADGHKNPR_{b}_u600.pt')]); a = LD.led(p, GIFTS[b], N, SEED, 8, [(2, 4), (3, 5), (2, 5)])[0].tolist(); c = G.grain(Pl, p, GIFTS[b], N, SEED); print(b, 'led.py', [round(x, 4) for x in a], 'mine', [round(x, 4) for x in c], '| L8 here %.3f, published %.3f' % (sum(a) / 3, z[str(b)]['LED8']), flush=True)
r, t, q = H.by_word(H.mk(H.Half, skins=(0, 1, 2, 3, 4, 5)), 4000, SEED); print('knows both halves: lowest cell of 12 words x 3 scenes', float(r.amin()), '| questions a cell', int(t.min()), '-', int(t.max()))
