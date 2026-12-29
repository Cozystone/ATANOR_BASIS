"""seat maker, 12-30, second part.  (1) what does the mended brain read of the old memory: the thinking core or the written sheets?  (2) after hours in which nobody comes (the home's own days; naming habit and naps as at home), who still hears a true call, and does it stay with its food?
(3) riding along: the mended brain hears, sees and feels in the same body while the old one still moves it, writes a memory of its own, and only then takes the hand.      python maker/move2.py N LIFE.."""
import sys, os; A_ = sys.argv[1:]; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]; sys.argv = ['x'] + A_
import move as Mv, torch, time; from move import Home, J, OP, N, DEV, first, memory, calls, knows, test, mean, f2, COL, OLD
def part(z, core, sheets): a, b = memory(z, 'own'), memory(z, 'blank'); return tuple((a if (core if k in (0, 2) else sheets) else b)[k] for k in range(len(a)))      # the core and the last look, or the sheets, the bank, the hand
print(time.strftime('%F %H:%M:%S'), 'copies', N, flush=True)
for LIFE in A_[1:]:
    z = torch.load(LIFE, map_location='cpu', weights_only=False); b = first(z); print('\nLIFE', LIFE.replace('\\', '/').split('scratchpad/')[-1], flush=True)
    test('new, only the core of the old memory', b, [('new', part(z, True, False))]); test('new, only the sheets of the old memory', b, [('new', part(z, False, True))])
    for br, how in (('old', 'own'), ('new', 'own'), ('new', 'blank')):
        h = Home(b, [(br, memory(z, how))], 77); t = 0
        for T in (290, 1490, 7190):
            at = [0., 0.]
            for _ in range(T - t):
                h.alone(1); at[0] += (h.met == h.food()).float().mean().item(); at[1] += (h.met < 0).float().mean().item()
            t0, t = t, T; test(f'{br}, {how}, {T} looks alone (at its food {at[0] / (T - t0):.2f}, rests {at[1] / (T - t0):.2f})', h.body(), [tuple(q) for q in h.minds])
    for how in ('blank', 'own'):      # riding along while somebody visits: twelve true calls and twelve silent moves, nine looks apart, as in the lead's visit; then five quiet minutes' less one
        h = Home(b, [('old', memory(z, 'own')), ('new', memory(z, how))], 78)
        for q in torch.randperm(24).tolist():
            k = h.other(); h.feed(k); h.look(k if q % 2 else None)
            for _ in range(8): h.look()
        test(f'old after that visit', h.body(), [tuple(h.minds[0])]); test(f'new rode along from {how}, hand over', h.body(), [tuple(h.minds[1])])
        h.alone(290); test(f'  .. and 290 looks later', h.body(), [tuple(h.minds[1])]); h.alone(20); test(f'  .. and after a nap', h.body(), [tuple(h.minds[1])])
print('GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
