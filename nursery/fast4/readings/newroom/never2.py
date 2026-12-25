"""12-25 10:56. Rooms these infants never lived in, exam form, no learning, a life of 64 looks one second apart, somebody holds the belly.  Settled before looking: an infant 'manages' a room it never lived in if its right share is .15 above the larger of (itself with the memory wiped at every look, the floor on record).
   python tmp/newroom/never2.py GROUP N ROOMS"""
import sys, os, importlib, json, time
grp, n, rooms = sys.argv[1], int(sys.argv[2]), sys.argv[3]; sys.path.insert(0, 'fast4'); sys.argv = sys.argv[:1] + ['-']
import torch; torch.set_num_threads(4)
import plain_5 as J, infant2 as I, flock as F
for m in ('rooms2', 'rooms3', 'rooms4', 'roomsE', 'roomsK', 'drawrooms', 'broad'): importlib.import_module(m)
S = 'out/snap/'; tp = lambda a, b: [f'{S}tp_ADGHKNPR_{x}_u600.pt' for x in range(a, b)]
G = dict(a=(18352385, tp(4271, 4275)), b=(18353409, tp(4275, 4279)), c=(18353417, tp(4279, 4283)), d=(18615561, tp(4283, 4287)))
if grp == 'old':
    import glob; f = [sorted(glob.glob(f'{S}g3b*_{x}_u2000.pt'))[0] for x in (3101, 3102, 3103, 3109, 3110, 3111)]; op = 3
else: op, f = G[grp]
p = J.load(f)
for k in rooms:
    t0 = time.time()
    try:
        r = J.sit(p, k, n, 9901, op, fed=True); w = J.sit(p, k, n, 9901, op, wipe=True, fed=True)
        print(json.dumps(dict(g=grp, room=k, right=[round(float(x), 3) for x in r], wiped=[round(float(x), 3) for x in w], floor=F.FLOOR.get(k), s=round(time.time() - t0, 1))), flush=True)
    except Exception as e: print(json.dumps(dict(g=grp, room=k, bad=repr(e)[:200])), flush=True)
