import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
HH = importlib.import_module('cheat_H'); N, SEED = int(argv[1]), int(argv[2])
for k, c in {'shape half only': HH.Half, 'shape half and one skin word (0)': HH.mk(HH.Half, skins=(0,)), 'shape half and one skin word (1)': HH.mk(HH.Half, skins=(1,)), 'shape half and one skin word (5)': HH.mk(HH.Half, skins=(5,)), 'all six skins, one shape (2)': HH.mk(HH.Half, shapes=(2,), skins=(0, 1, 2, 3, 4, 5))}.items(): say(k, room_H(c, N, SEED))
