"""Does living make the next new thing easier?  (12-30 01:00; the test four of the table named as the one that would change their mind)
A young brain (yest2: it lived rooms 8 9 P R A before birth) meets new kinds one after another in its life.  Every day it lives PER new rooms and PER old ones, every night it goes through what it lived lately and ITS OWN weights change, by food alone (its own wholeness), as in rearing; no notebooks, no store beside the brain.
ORDER=DyI : the kinds in the order they are met; 'o' in the order = that long only old rooms (mere age, the twin).
Read: how right it chooses in the new kind (2000 lives, never the lived ones) after 0, 1/8, 1/4, 1/2 and all of TOT new rooms, and what is left of childhood and of the kinds met before.  A kind met third against the same kind met first, and against the same kind met after mere age.
ORDER=DyI python night/live/growth.py PER KEEP EP LR TOT FILE..      C E S are never lived here"""
import sys, os, time; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); E, J, DEV = Y.E, Y.J, Y.DEV; OP = 1901858568; CHILD = os.environ.get('CHILD', '89PRA'); ORDER = os.environ['ORDER']; PER, KEEP, EP, LR, TOT, F = int(ARG[0]), int(ARG[1]), int(ARG[2]), float(ARG[3]), int(ARG[4]), ARG[5:]; assert not set(ORDER) & set('CES')
M = len(F); th = E.load(F); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(7); torch.manual_seed(7); f = lambda x: ' '.join('%.2f' % float(v) for v in x)
def exam(ks, n=600):
    with torch.no_grad(): a = Y.lives(E.named(th), [(k, n) for k in ks], OP, 424242, True, floors=(.2,)); return {k: a[k][0] for k in ks}
cat = lambda a, b: tuple(None if x is None else torch.cat([x, y], 2)[:, :, -KEEP:].contiguous() for x, y in zip(a, b))
def live(ks, seed):
    n = max(1, PER // len(ks))
    with torch.no_grad(): return Y.lives(E.named(th), [(k, n) for k in ks], OP, seed, act=True, floors=(0., .2), harm=1., rec=True)[1]
new = [k for k in dict.fromkeys(ORDER) if k != 'o']; base = exam(list(CHILD) + new); t0 = time.time(); met = []; lived = 0
print(time.strftime('%F %H:%M'), 'ORDER', ORDER, '| rooms a day', PER, 'new and', PER, 'old | gone through', KEEP, 'x', EP, 'rate', LR, '| before:', {k: f(v) for k, v in base.items()}, flush=True); old = None
for pos, k in enumerate(ORDER):
    buf = None; marks = [TOT // 8, TOT // 4, TOT // 2, TOT]; done = 0
    if k != 'o': print(f'  place {pos + 1} kind {k} | start {f(exam([k], 2000)[k])}', flush=True)
    while done < TOT:
        Zs = []
        if k != 'o': Z = live([k], 99000000 + lived); buf = Z if buf is None else cat(buf, Z); Zs.append(buf)
        Zo = live(list(CHILD) + [q for q in met if q != 'o'], 98000000 + lived); old = Zo if old is None else cat(old, Zo); Zs.append(old); done += PER; lived += PER
        E.learn_many(th, opt, Zs, g, opts=opts, gams=[.95] * len(Zs), lr=LR, epochs=EP, parts=4, cuts=[1] * len(Zs))
        while marks and done >= marks[0]:
            if k != 'o': r = exam([k], 2000)[k]; print(f'  place {pos + 1} kind {k} | {done:5d} rooms: {f(r)} mean {float(r.mean()):.3f} | {time.time() - t0:.0f} s', flush=True)
            marks.pop(0)
    met.append(k); e = exam(list(CHILD) + new); print(f'  after place {pos + 1}: childhood {f(torch.stack([e[c] for c in CHILD]).mean(0))} (was {f(torch.stack([base[c] for c in CHILD]).mean(0))}) | new kinds', {c: f(e[c]) for c in new}, '| broken', opt.bad.int().tolist(), flush=True)
os.makedirs('night/live/growth', exist_ok=True); torch.save([{k: v[m].clone().cpu() for k, v in E.named(th).items()} for m in range(M)], f'night/live/growth/{ORDER}.pt'); print('END', ORDER, f'{time.time() - t0:.0f} s')
