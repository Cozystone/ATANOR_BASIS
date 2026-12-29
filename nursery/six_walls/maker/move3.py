"""seat maker, 12-30, third part: does the mended brain HOLD the names it was taught at home, as long as the home brain does?
The same visit for all (the lead's of 01:00: the food moved 24 times, nine looks apart, twelve times with its true name), then nobody comes; true calls are asked on copies after 0, 290, 1490 and 3590 looks (naps and naming habit as at home).
stays = the home brain, as it is | moves in = the mended brain takes the memory as saved, before the visit | rides along = the mended brain starts blank in the same body during the visit, the home brain moves the body, then hands over      python maker/move3.py N LIFE.."""
import sys, os; A_ = sys.argv[1:]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; sys.argv = ['x'] + A_
import move as Mv, torch, time; from move import Home, N, first, memory, test
def visit(h):
    for q in torch.randperm(24, generator=torch.Generator().manual_seed(5)).tolist():
        k = h.other(); h.feed(k); h.look(k if q % 2 else None)
        for _ in range(8): h.look()
if __name__ != '__main__': A_ = A_[:1]      # only visit() is wanted
else: print(time.strftime('%F %H:%M:%S'), 'copies', N, flush=True)
for LIFE in A_[1:]:
    z = torch.load(LIFE, map_location='cpu', weights_only=False); b = first(z); print('\nLIFE', LIFE.replace('\\', '/').split('scratchpad/')[-1], flush=True); h = Home(b, [('old', memory(z, 'own')), ('new', memory(z, 'blank'))], 78); visit(h); body = h.body(); old, rode = (tuple(q) for q in h.minds)
    m = Home(b, [('new', memory(z, 'own'))], 78); visit(m); m.minds = [m.minds[0]]
    for name, bd, mind, Ts in (('stays', body, old, (0, 290, 1490, 3590)), ('moves in', m.body(), tuple(m.minds[0]), (0, 290, 1490, 3590)), ('rides along', body, rode, (0, 290))):
        a = Home(bd, [mind], 79); t = 0
        for T in Ts: a.alone(T - t); t = T; test(f'{name}, {T} looks after the visit', a.body(), [tuple(a.minds[0])])
if __name__ == '__main__': print('GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), time.strftime('%H:%M:%S'))
