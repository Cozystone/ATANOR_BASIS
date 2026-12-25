"""The six extra readings, in one go, for grown infants (processor only; about two minutes an infant with three runs side by side).   python extra.py N SEED FILE:GIFTS ..      or  python extra.py N SEED beings   (hand-written beings that have, or lack, what is asked)
Rk   R4, lowest of its four cells, only at flips that follow a right act that went unpaid (one look in ten) line .65   last-outcome reflex .000, a patient bit for the lamp .90-.97; stands beside R4, not in its place
Nb   timing ruler at uneven looks, the body burning twice as fast from 24 s on (waits begun after that)   line .12   belly as an hour-glass .41
Kw   strict.py's room_K.worst: worst of the five list places minus false taking                            line .50   any being with four slots or fewer .000
Hw   how many of the 12 exam words are right (> .50) in all three kinds of scene                           line 12    one matrix 10, rote 8, one skin-word 2
Lg   order against the grain: lowest of nine cells (2-4 3-5 2-5; 5>6, 4>5 or 1>2 shown four times as often) line .60   best rival without an order .54
Pb   share of lives in which each of the two measures alone is followed rightly after the life              line .75   one measure .33
D-   D3 and F with the given hand map (or the learnt hand) taken away (nothing to pass: it says what the hand does)
Nq   room N, right of those asked, with looks .9, 1 and 1.1 seconds apart (the childhood of some knows 1 second well)
Nh   room N, right of those asked, when every bite tastes alike, however late it was
Refuses the judged infants unless the environment says SCORES_DUE=1.  Decides nothing: it chooses the words that may be said beside a line."""
import importlib, sys as _s
argv = _s.argv; _s.argv = [argv[0], argv[1], argv[2]]
from read import *
G, H, RR, P4, N4, K_, D_ = (importlib.import_module(m) for m in ('cheat_G2', 'cheat_H', 'cheat_R', 'cheat_P4', 'cheat_N4', 'cheat_K', 'cheat_D')); N, SEED = int(argv[1]), int(argv[2]); o0 = torch.zeros(1, dtype=torch.int32)
def burn(m, n, f=2.):
    E.BURN[0] = (24., f); r = CK.clock([m], o0, n, SEED)[0, :, 0].tolist(); E.BURN[0] = None; return r
def paced(m, n, g): e = live([m], rooms([{'N': n}]), SEED * 10 + ord('N'), HID | GREEDY, floor=.2, gap=g)[6][0]; return float(e[:, 0].sum() / e[:, 1].sum())
def row(name, m, J, p, op, off=None, only='R N K H L P D'):
    out = []
    if 'R' in only: u = RR.unlucky(m, 2 * N, SEED); out.append('Rk %.2f (all four together %.3f)' % (min(u['four'][0]), u['after_bad_luck'][0]))
    if 'N' in only: b1, b2 = burn(m, N // 2, 1.), burn(m, N // 2); out.append('Nb %.3f (x1 %.3f)' % (b2[3], b1[3])); q_ = [paced(m, N, g) for g in (.9, 1., 1.1)]; E.HUSH[0] = True; h_ = paced(m, N, 1.); E.HUSH[0] = False; out.append('Nq %.3f %.3f %.3f' % tuple(q_)); out.append('Nh %.3f' % h_)
    if 'K' in only: k = room_K(m, N, SEED); out.append('Kw %.3f (Ks %.3f)' % (k['Kworst'][0], k['Ks'][0]))
    if 'H' in only: r, t, q = H.by_word(m, 2 * N, SEED); low = r.amin(0); out.append('Hw %d of 12, lowest %.2f [%s]' % (int((low > .5).sum()), float(low.min()), ' '.join(f'{int(a)}{int(b)}' for (a, b), v in zip(q.tolist(), low.tolist()) if v <= .5)))
    if 'L' in only and J: c = G.cells(J, p, op, N, SEED); out.append('Lg %.3f (%.3f) even %.3f' % (float(c[[1, 3, 4]].min()), .5 / math.sqrt(N), float(c[0].mean())))
    if 'P' in only: b = P4.both(m, N // 2, SEED)['both']; out.append('Pb %.3f (%.3f)' % b)
    if 'D' in only and off: a, z = room_D(m, N // 2, SEED), room_D(off, N // 2, SEED); out.append('D3 %.3f F %.3f, map away %.3f %.3f' % (a['D3'][0], a['F'][0], z['D3'][0], z['F'][0]))
    print(f'{name:44s}', ' | '.join(out), flush=True)
class Clock(N4.Timer):
    """a true clock: is told how many seconds each look lasted (as gift 2048 tells the gates)"""
    timed = True
    def act(s, x, el): s.el = el; return N4.Timer.act(s, x)
if __name__ == '__main__':
    if argv[3] == 'beings':
        V1 = (1., 0., -1.); mk = G.mk
        row('R: flips with the lamp, last outcome', RR.Flip, None, None, 0, only='R'); row('R: one bit for the lamp, patient (3)', mk(RR.Bit, twice=3), None, None, 0, only='R')
        row('N: hour-glass', mk(N4.Glass, fine=.12, back=.3), None, None, 0, only='N'); row('N: counts looks', N4.Timer, None, None, 0, only='N')
        row('K: three fixed slots', mk(K_.Slots, k=3), None, None, 0, only='K'); row('K: four fixed slots', mk(K_.Slots, k=4), None, None, 0, only='K'); row('K: five slots', mk(K_.Slots, k=5), None, None, 0, only='K')
        row('H: shape half and one skin', mk(H.Half, skins=(0,)), None, None, 0, only='H'); row('H: rote', mk(H.Rote, width=1.), None, None, 0, only='H'); row('H: one matrix', H.Line, None, None, 0, only='H'); row('H: both halves', mk(H.Half, skins=(0, 1, 2, 3, 4, 5)), None, None, 0, only='H')
        for k, c in (('L: surprise .3', mk(G.Surprise, rate=.3)), ('L: surprise .5', mk(G.Surprise, rate=.5)), ('L: surprise .7', mk(G.Surprise, rate=.7)), ('L: halo, two steps', G.Halo2), ('L: keeps the order', G.Order)): row(k, None, FakeJ(c), {'where': [0]}, 0, only='L')
    else:
        for z in argv[3:]:
            f, op = z.rsplit(':', 1); op = int(op); b = os.path.basename(f)
            if b.startswith(('g3u', 'g3w')) and os.environ.get('SCORES_DUE') != '1': print('left alone (judged infant):', b); continue
            p = Pl.load([f if os.path.isabs(f) else os.path.join(E.NUR, f)]); m = lambda n, off=0: Infant(n, p, op, off); row(b[:-3], m, Pl, p, op, (lambda n: Infant(n, p, op, 1)) if op & 1 else (lambda n: Infant(n, p, op, Pl.LEAD | 8)) if op & Pl.LEAD else None)
