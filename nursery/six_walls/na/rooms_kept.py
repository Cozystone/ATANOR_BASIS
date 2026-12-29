"""If every room had a memory of its own, would a child that comes back know the room?   (12-30 05:25, seat na.)  The life of gate 11 as it stands in eleven.py / gates/one11.py (one life never cut, another room every day, then all of them again in drawn order, STAY looks each, and rooms never seen in between); nothing is learnt.  Here the room is TOLD (a ceiling, not a gift): when the child leaves a room, a part of its fast memory is put away under that room, and when it comes back it is given again; a room never seen begins blank.
   What is put away:  -      nothing (as lived)
                      B      reckoning of belief and what lies on the board (st[5] but the sound just heard)
                      M      all that is laid down: sheets, older sheet, hand's table, board, belief
                      MH     that and the core's thought
                      or any of the letters  H core's thought (176) | O older sheet (24 x 24) | T hand's table (16) | S the sixteen sheets | B board and belief
   Eleven maps for eleven rooms: Alme et al. 2014 (the rat's hippocampus lays another map for every room over the same cells)
   GIFTDIR=pair_live PAIRS=1 SHEETS=16 python ../na_check/rooms_kept.py N SHEET KINDS DAYS BT KEEP BRAIN..     env ORDERS WAYS"""
import os, sys; SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eleven.py'), encoding='utf-8').read(); WAYS = os.environ.get('WAYS', '-,B,M,MH').split(',')
def R(a, b, k=1):
    global SRC; assert SRC.count(a) == k, (a, SRC.count(a)); SRC = SRC.replace(a, b)
R("V2 = len(files), 2 * len(KEEPS)", "V2 = len(files), len(WAYS)")
R("    for v, k_ in enumerate(KEEPS): p['pair.pace'][2 * v * B:2 * (v + 1) * B, 1] = k_", "    p['pair.pace'][:, 1] = KEEPS[0]")
R("bl = torch.tensor([v % 2 == 1 for v in range(V2) for _ in range(B)], device=DEV)", "way = [WAYS[v] for v in range(V2) for _ in range(B)]; has = lambda c: torch.tensor([c in w for w in way], device=DEV); SHELF = [{} for _ in range(Q)]; WHERE = [None] * Q")
i = SRC.index("        if s_ == days * BT: st ="); j = SRC.index("\n", i); SRC = SRC[:i] + '''        now = [x[0] for x in at]
        for q in range(Q):      # at a doorway: put away, and give again what was put away here (or nothing)
            if now[q] == WHERE[q]: continue
            c = slice(q * n, (q + 1) * n)
            if WHERE[q] is not None: SHELF[q][WHERE[q]] = tuple(x[:, c].clone() for x in st)
            if WHERE[q] is not None:
                new = SHELF[q].get(now[q], tuple(x[:, c] for x in blank)); st = tuple(x.clone() for x in st)
                for j, x in enumerate(st):
                    if j == 2: continue
                    sel = (has('H') if j == 0 else has('M') | has(' O.TSBT'[j])).view(-1, *[1] * (x.dim() - 1)); keep = x[:, c].clone(); got = torch.where(sel, new[j], keep)
                    if j == 5: e_ = J.O1 + J.GV; got[..., e_:e_ + 8] = keep[..., e_:e_ + 8]
                    x[:, c] = got
            WHERE[q] = now[q]''' + SRC[j:]
i = SRC.index("for i, k_ in enumerate(KEEPS):"); SRC = SRC[:i] + '''for v, nm in enumerate(WAYS):
    ld = lambda rs, x=back: (m(x, rs, 0, 8) - m(x, nev, 0, 8))[v]
    print(f'{nm:3s} | back, looks 1-8: {f(m(back, range(days), 0, 8)[v])} (older half {f(m(back, old, 0, 8)[v])}) never seen {f(m(back, nev, 0, 8)[v])} | LEAD {f(ld(range(days)))} older half {f(ld(old))} (line .15) || had to take one: back {f(m(must, range(days), 0, 8)[v])} never {f(m(must, nev, 0, 8)[v])} lead {f(ld(range(days), must))} | looks 9-16 back {f(m(back, range(days), 8, 16)[v])} never {f(m(back, nev, 8, 16)[v])} | end of a day {f(end[:, v].mean(0))} | first 24 looks of a day {f(first[1:, v].mean(0))}')
    for k in kinds: rs, ns = [r for r in range(days) if kn[r] == k], [r for r in nev if kn[r] == k]; print('      ', k, 'back', f(m(back, rs, 0, 8)[v]), '| never', f(m(back, ns, 0, 8)[v]), '| end of its days', f(end[rs, v].mean(0)), '| by look, had to take one', ' '.join('%.2f' % float(must[rs, t, v].mean()) for t in range(8)), 'never', ' '.join('%.2f' % float(must[ns, t, v].mean()) for t in range(8)))
print(time.strftime('%H:%M:%S'), 'END %.0f s' % (time.time() - t0))
'''
exec(compile(SRC, 'rooms_kept', 'exec'), {'__name__': '__main__', '__file__': os.path.abspath(__file__), 'WAYS': WAYS})
