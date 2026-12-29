"""The life of gate 11 (eleven.py: twelve days in twelve rooms, never cut, then all of them again and rooms never seen) with the table of scene.py: what is in view calls back what was held there.  Nobody says which room it is.   (12-30 05:50, seat na)
   WAYS: -  as lived | told:LETTERS  every room with a memory of its own, the room is told (the ceiling) | sc:LETTERS  called back by the view | mix:LETTERS  the same table, but its addresses are drawn by lot at every look (the mindless twin).   LETTERS as in rooms_kept.py: H core's thought, O older sheet, T hand's table, S sheets, B board and belief, M = OTSB
   GIFTDIR=pair_live PAIRS=1 SHEETS=16 python ../na_check/scene_rooms.py N SHEET KINDS DAYS BT KEEP BRAIN..     env ORDERS WAYS WIDE FEW RATE FADE"""
import os, sys; SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eleven.py'), encoding='utf-8').read(); WAYS = os.environ.get('WAYS', '-,told:M,sc:M,told:MH,sc:MH').split(',')
def R(a, b, k=1):
    global SRC; assert SRC.count(a) == k, (a, SRC.count(a)); SRC = SRC.replace(a, b)
R("V2 = len(files), 2 * len(KEEPS)", "V2 = len(files), len(WAYS)")
R("    for v, k_ in enumerate(KEEPS): p['pair.pace'][2 * v * B:2 * (v + 1) * B, 1] = k_", "    p['pair.pace'][:, 1] = KEEPS[0]")
R("bl = torch.tensor([v % 2 == 1 for v in range(V2) for _ in range(B)], device=DEV)", "way = [WAYS[v] for v in range(V2) for _ in range(B)]; import scene; has = lambda c: torch.tensor([w[:5] == 'told:' and c in w[5:] for w in way], device=DEV); own = lambda c: torch.tensor([w[:3] in ('sc:', 'mix') and c in w.split(':')[1] for w in way], device=DEV); E_ = J.O1 + J.GV; SC = scene.Scene(st, {2: 'all', 5: (E_, E_ + 8)}, int(os.environ.get('WIDE', 256)), float(os.environ.get('FEW', .02)), float(os.environ.get('FADE', .9)), float(os.environ['SHARP']) if os.environ.get('SHARP') else None, pic=int(os.environ.get('PIC', 64))); print('one table', SC.numbers(), 'numbers a child, for ever', flush=True); ON = torch.cat([((own('H') if j == 0 else own('M') | own(' O.TSBT'[j]))[:, None].expand(-1, z)) for j, z in enumerate(SC.size)], 1)[:, None].float(); GO = torch.zeros(R_, 1000 + STAY, M); SC.lot = torch.tensor([w[:3] == 'mix' for w in way], device=DEV)[:, None, None]; SHELF = [{} for _ in range(Q)]; WHERE = [None] * Q")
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
            WHERE[q] = now[q]
        st = SC.enter(st, look, ON)''' + SRC[j:]
i = SRC.index("for i, k_ in enumerate(KEEPS):"); SRC = SRC[:i] + '''for v, nm in enumerate(WAYS):
    ld = lambda rs, x=back: (m(x, rs, 0, 8) - m(x, nev, 0, 8))[v]
    print(f'{nm:3s} | back, looks 1-8: {f(m(back, range(days), 0, 8)[v])} (older half {f(m(back, old, 0, 8)[v])}) never seen {f(m(back, nev, 0, 8)[v])} | LEAD {f(ld(range(days)))} older half {f(ld(old))} (line .15) || had to take one: back {f(m(must, range(days), 0, 8)[v])} never {f(m(must, nev, 0, 8)[v])} lead {f(ld(range(days), must))} | looks 9-16 back {f(m(back, range(days), 8, 16)[v])} never {f(m(back, nev, 8, 16)[v])} | end of a day {f(end[:, v].mean(0))} | first 24 looks of a day {f(first[1:, v].mean(0))}')
    for k in kinds: rs, ns = [r for r in range(days) if kn[r] == k], [r for r in nev if kn[r] == k]; print('      ', k, 'back', f(m(back, rs, 0, 8)[v]), '| never', f(m(back, ns, 0, 8)[v]), '| end of its days', f(end[rs, v].mean(0)), '| by look, had to take one', ' '.join('%.2f' % float(must[rs, t, v].mean()) for t in range(8)), 'never', ' '.join('%.2f' % float(must[ns, t, v].mean()) for t in range(8)))
print(time.strftime('%H:%M:%S'), 'END %.0f s' % (time.time() - t0))
'''
a_ = SRC.index("        now = [x[0] for x in at]"); b_ = SRC.index("        st = SC.enter(st, look, ON)"); part = SRC[a_:b_]; SRC = SRC[:a_] + SRC[b_ + len("        st = SC.enter(st, look, ON)") + 1:]
LN_ = "        look = big(lambda v, q: w[v][q].look).view(M, NN, *w[0][0].look.shape[1:]);"; assert SRC.count(LN_) == 1; SRC = SRC.replace(LN_, part + LN_ + " st = SC.enter(st, look.float(), ON);")
BE = "g1('sound'), felt, st, op);"; assert SRC.count(BE) == 1; SRC = SRC.replace(BE, BE + " SC.keep(st);")
SRC = SRC.replace("        if s_ in (100, days * BT // 2):", "        for q in range(Q): GO[at[q][0], at[q][1]] += SC.go[:, q * n:(q + 1) * n].mean(1).cpu() / Q\n        if s_ in (100, days * BT // 2):")
SRC = SRC.replace("print(time.strftime('%H:%M:%S'), 'END", "print('called back, by look of a return: ' + ' | '.join(w + ' known ' + ' '.join('%.2f' % float(GO[:days, 1000 + t].mean(0).view(V2, B)[v].mean()) for t in range(6)) + ' never seen ' + ' '.join('%.2f' % float(GO[days:, 1000 + t].mean(0).view(V2, B)[v].mean()) for t in range(4)) + ' | first look of a return, by kind ' + ' '.join(k + ' %.2f' % float(GO[[r for r in range(days) if kn[r] == k], 1000].mean(0).view(V2, B)[v].mean()) for k in kinds) + ' | within a day (looks 20-100) ' + ' '.join(k + ' %.2f' % float(GO[[r for r in range(days) if kn[r] == k], 20:100].mean((0, 1)).view(V2, B)[v].mean()) for k in kinds) for v, w in enumerate(WAYS)))\nprint(time.strftime('%H:%M:%S'), 'END")
exec(compile(SRC, 'scene_rooms', 'exec'), {'__name__': '__main__', '__file__': os.path.abspath(__file__), 'WAYS': WAYS})
