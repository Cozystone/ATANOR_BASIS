"""seat maker, 12-30 05:05, walls 4 and 3: one life in a newborn body that learns from its own pictures alone (body.py; the simulator no longer tells it when it met a thing).
Four births of the brain, not touched; each in PER lives.  Of every birth half the lives reach for what their brain wishes, half have their arm sent to a place by lot (ga's question: does wishing teach the hand better than chance?).
They live with 10,000 films and with words and people the exam never uses; the exam, body and brain held still, has films, words and people never met, and by turns: wishing, memory wiped, sent by lot.
python one_life2.py ROOMS PER DICE TAG      env FROM=TAG go on from there   AFTER=rooms of each exam   EVERY=8      one room = 64 looks = 80 s of life"""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE]; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_num_threads(4)
import body
I, J = Y.I, Y.J; OP = 1901858568; ROOMS, PER, DICE, TAG = int(ARG[0]), int(ARG[1]), int(ARG[2]), ARG[3]; BIRTHS = (4283, 4284, 4285, 4286); N = 4 * PER; EVERY, AFTER, FROM = int(os.environ.get('EVERY', 8)), int(os.environ.get('AFTER', 6)), os.environ.get('FROM'); p = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in BIRTHS]); LOT = np.arange(N) % 2 == 1
B = body.Body(N, DICE); I.WORLDS['#'] = B.room('9'); I.FLOOR['#'] = .5; z = torch.load(HERE + f'life2_{FROM}.pt', map_location='cpu', weights_only=False) if FROM else None; z and B.back(z['body']); done, log = (z['rooms'], z['log']) if z else (0, []); B.lot = LOT; t0 = time.time(); print(time.strftime('%F %T'), 'lives', N, '| going on from room' if FROM else '| newborn', done or '', flush=True)
def day(k, hid, wiped=False):
    made = []; R = I.WORLDS['#']
    class Kept(R):
        def start(s): super().start(); made.append(s)
    I.WORLDS['#'] = Kept
    try:
        with torch.no_grad(): Y.lives(p, [('#', PER)], OP, DICE * 10000 + k, hid, act=not hid, reset=wiped, floors=(.2,))
    finally: I.WORLDS['#'] = R
    return {q: x.copy() for q, x in made[0].count.items()}
def line(cs):
    f = lambda ix: (lambda s: (lambda d: f"right {d('right', 'asked'):.3f} of {int(s['asked'])}, wished right {d('wished', 'asked'):.3f}, reaches {s['reached'] / (64 * len(ix) * len(cs)):.2f}, lands on the thing it goes to {d('landed', 'real'):.3f}, sees {d('found', 'there'):.3f}, true {d('found', 'taken'):.3f}")(lambda a, b: s[a] / max(1, s[b])))({k: sum(c[k][ix].sum() for c in cs) for k in body.KEYS})
    return 'WISH ' + f(np.where(~LOT)[0]) + ' | LOT ' + f(np.where(LOT)[0])
few = []
for k in range(done, done + ROOMS):
    t = time.time(); few.append(day(k, False)); a = time.time(); B.learn(); b = time.time(); log.append(few[-1])
    if (k + 1) % EVERY == 0 or k == done + ROOMS - 1: print(f"{time.strftime('%T')} {(k + 1) * 64 * 1.24 / 60:4.0f} min | {line(few)} | changes seen a life {B.nt.mean():.0f} (least {B.nt.min()}), sure hands {int(B.ready.sum())} of {N} | a look {(a - t) / 64 * 1000:.0f} ms, practising {b - a:.1f} s", flush=True); few = []; torch.save(dict(body=B.keep(True), rooms=k + 1, log=log), HERE + f'life2_{TAG}.pt')
B.frozen = True
for name, wiped, lot in (('EXAM wishing', False, False), ('EXAM memory wiped', True, False), ('EXAM sent by lot', False, True))[:3 if AFTER else 0]: B.lot = lot; B.r = np.random.default_rng(DICE + 999); print(time.strftime('%T'), f'{name:18s} |', line([day(9000 + k, True, wiped) for k in range(AFTER)]), f'| {time.time() - t0:.0f} s', flush=True)
