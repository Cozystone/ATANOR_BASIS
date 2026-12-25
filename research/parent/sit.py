"""The parent's seat (12-26).  One child, three coloured things, and a person who decides look by look what to say and what feeds.  Here the person is Claude, asked by the founder to bring the child up.
The words are real sound waves heard through body/ear.py.  The child is never paid for doing as told: only food is food.  Its brain's wires are not touched here; what it learns in a sitting it learns within that life.
python parent/sit.py BRAIN 'commands'      one command a look:  n = name what it has just touched   c:red = call "red"'s name   . = say nothing   feed:blue before any of them = from this look on blue feeds (nobody tells)
the whole sitting is lived again from the start at every call, so commands only ever get longer.  QUIET=1: the same sitting with my voice off"""
import sys, os; F, CMD = sys.argv[1], sys.argv[2].split(); sys.path[:0] = ['fast9', '.', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y, room8n as R8, infant2 as I, eye8, talk
J, DEV, OP = Y.J, Y.DEV, 1901858568; COL = ['red', 'blue', 'yellow']; WORD = ['moloo', 'keeto', 'bola']; WID = [0, 1, 3]; QUIET = bool(os.environ.get('QUIET')); FROM = int(os.environ.get('SHOW', 0))
class Home(R8.W8):
    def start(s): super().start(); s.base = eye8.look(torch.tensor([[[1., .1, .1], [.1, .2, 1.], [1., .9, .1]]], device=DEV)); s.slip[:] = 0; s.haz[:] = 0; s.know[:] = 1; s.stay[:] = True; s.o[:] = torch.arange(3, device=DEV); s.drain[:] = .05; s.role[:] = torch.tensor([0, 1, 2], device=DEV)
    def feed(s, k): s.role[0, :] = torch.tensor([0 if j == k else 1 + (j - k) % 3 // 2 for j in range(3)], device=DEV)
with torch.no_grad():
    p = J.load([F]); g = torch.Generator(device=DEV).manual_seed(int(os.environ.get('DAY', 1))); w = Home(1, g, True); w.floor = 0.; st = J.fresh(1, 1, opts=OP); felt = torch.zeros(1, 17, device=DEV); V = talk.voices()[1]; mean, cnt, met, t = torch.zeros(8, device=DEV), 0, None, 0; ev = lambda x: x.view(1, 1, *x.shape[1:]).float()
    for c in CMD:
        if c.startswith('feed:'): w.feed(COL.index(c[5:])); (t >= FROM) and print(f'      (now {c[5:]} feeds; not told)'); continue
        w.sense(); who = met if c == 'n' else COL.index(c[2:]) if c.startswith('c:') else None; call = c.startswith('c:') and not QUIET; snd = torch.zeros(1, 8, device=DEV)
        if who is not None and not QUIET: x = V[WID[who], int(torch.randint(0, 9, (1,), generator=g, device=DEV))]; cnt += 1; mean = mean + (x - mean) / cnt; x = x - mean * (cnt >= 2); snd = 1.4 * torch.nn.functional.normalize(x, dim=0)[None]
        lg, v, _, st = J.beat(p, ev(w.look), ev(w.store), ev(torch.full((1,), float(call), device=DEV)), ev(snd), ev(felt), st, OP); pr = lg[0, 0].softmax(0); a = lg.reshape(1, 4).argmax(1); al = w.alive.clone(); look = w.look.clone(); fd = int(w.role[0].argmin()); r, e, *_ = w.step(a); felt = J.felt_of(look, e, a, r, al); met = int(e) if int(e) < 3 else None
        if t >= FROM: print(f"{t:3d} I: {'(voice off)' if QUIET and who is not None else 'come, ' + WORD[who] + '!' if call else WORD[who] if who is not None else '...':14s} child: {'reaches for ' + COL[met] if met is not None else 'rests':20s} {'ate' if met == fd else '':4s} belly {float(w.store):.2f}  leaning " + ' '.join(f'{n[0]} {float(q):.2f}' for n, q in zip(COL + ['rest'], pr)) + ('' if bool(w.alive[0]) else '  DEAD'))
        t += 1
