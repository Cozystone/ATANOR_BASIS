"""Rooms where three clues count together (roomLot.Lot3), rooms of two, rooms of childhood: the board as it was (voices of one and two) against the board with voices of three folded onto few cells.   (12-30 06:40, seat na; the lead's fourth test: .37 -> .70)
   GIFTDIR=pair_three PAIRS=1 SHEETS=16 PATCHES='<ten> LPA~64 ..' python ../na_check/three.py STRANDS DICE LOOKS BRAIN..       ROOMS=SPN,SCP,..   from nursery
   both arms live in the same brain and the same rooms; 'twos': the voices of three are never heard (their share is nought).   LET=1: with letting go (LETNUM or let_21.pt)"""
import sys, os; A_ = sys.argv[1:]; S_, D_, LK, FILES_ = A_[0], int(A_[1]), int(A_[2]), A_[3:]; sys.argv = ['x', S_, '1', str(D_), 'child', *FILES_]; SRC = open('../na_check/door3.py', encoding='utf-8').read().split('# 1. the numbers')[0]; a = "one_room = lambda k: type('q', (RL.Lot,), dict(only=RULES[k])) if k in RULES else I.WORLDS[k]"; assert SRC.count(a) == 1
SRC = SRC.replace(a, "CL = dict(S=RL.S, C=RL.C, P=RL.P, L=RL.L_, N=RL.N_, B=RL.B_, A=RL.L_, E=RL.B_)\none_room = lambda k: type('q3', (RL.Lot3,), dict(three=tuple(CL[c] for c in k))) if len(k) == 3 and k.isupper() else type('q', (RL.Lot,), dict(only=RULES[k])) if k in RULES else I.WORLDS[k]"); exec(compile(SRC, 'door3', 'exec'))
f_ = J.load(FILES); B = len(FILES); W3 = torch.tensor([len(x.split('~')[0]) == 3 for x in J.PAT], device=DEV); ARMS = ['twos', 'threes']; al = [(a, b) for b in range(B) for a in ARMS]; p = {k: torch.cat([v[b:b + 1] for _, b in al]) for k, v in f_.items()}; p['pair.trust'] = p['pair.trust'].clone(); say('patches', J.PAT, 'cells', J.CUT[-1], '| numbers of fast memory', J.WIDTH5, '| MET', getattr(J, 'MET', '-'), 'AWAKE', getattr(J, 'AWAKE', '-'))
for m, (a, b) in enumerate(al):
    if a == 'twos': p['pair.trust'][m, W3] = -99.
if os.environ.get('LET') == '1': t = torch.load('../na_check/let_21.pt'); p['pair.let'] = torch.stack([t['worse'][t['files'].index(FILES[b])] for _, b in al]).to(DEV)
cuts = [c for c in ((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)) if c[1] <= LK]; print('had to take one, by looks', ' '.join(f'{a + 1}-{b}' for a, b in cuts), '|| by the hand, the last of these', flush=True); tot = {}
for G in os.environ.get('ROOMS', 'SPN,SCP,CAN,SCN,PLN,SPB,two,child').split(','):
    rooms = {'two': list('SC SP SL SN CP CL CN PL PN'.split()), 'child': list(CHILD)}.get(G, [G]); acc = 0
    for r in rooms:
        mu, ha = live(p, [False] * len(al), [r], D_ + sum(map(ord, r)), 1, LK); acc = acc + torch.stack([torch.stack([mu[0, x:y].mean(0) for x, y in cuts] + [ha[0, cuts[-1][0]:cuts[-1][1]].mean(0)])]) / len(rooms)
        if len(rooms) > 1: tot[G, r] = mu[0, cuts[-1][0]:cuts[-1][1]].mean(0)
    for m, (a, b) in enumerate(al): print(f'  {G:6s} {SHORT[b]} {a:7s}', ' '.join('%.2f' % float(v) for v in acc[0, :-1, m]), '|| %.2f' % float(acc[0, -1, m]), flush=True)
    if len(rooms) > 1: print('     last part, threes less twos, room by room:', ' '.join(f'{r} ' + '/'.join('%+.2f' % float(tot[G, r][2 * b + 1] - tot[G, r][2 * b]) for b in range(B)) for r in rooms), flush=True)
say('END %.0f s' % (time.time() - t0))
