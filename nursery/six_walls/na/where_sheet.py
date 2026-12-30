"""where_sheet.py (12-30 11:41, seat na): WHICH of the sixteen sheets gives the hand its use of 'how it is got here' ; and is it still there in the body of the home child, without my two parts (the pairs' sheets, trust by food) ?
   where_held.py with ORDER=lot, word for word but for what is exchanged just before the question: one sheet alone (its number), or the old two, or all sixteen, or the old two are emptied.   Asked after round 4 and 8 24 96 looks of other life led by lot.
   env BODY=gift (as how2 was taught) | home (no pairs, trust as the home child has it, its own numbers of trust from birth)      python where_sheet.py SHEET LIVES FILE:copies"""
import os; HOME_ = os.environ.get('BODY') == 'home'; s = open('../na_check/where_held.py', encoding='utf-8').read()
def put(a, b, c=1):
    global s; assert s.count(a) == c, (s.count(a), a[:90]); s = s.replace(a, b)
if HOME_: [os.environ.pop(k, None) for k in ('PAIRS', 'SHEETS', 'MET', 'AWAKE', 'LETNUM')]; os.environ['GIFTDIR'] = 'food_gift'; put("os.environ['FOOD'] = '1'", "os.environ['FOOD'] = '0'"); put('OP = gift.OP', 'OP = 1901858568')
put("for nm, js in parts(st).items(): out[when, 'READ ' + nm] = told(torch.cat([st[j][0].reshape(n, -1).float() for j in js], 1), cell)", "pass")
put("for nm, js in {'her own': [], **parts(st)}.items():", "for nm, fn in WAYS_.items():")
put("s_ = tuple(x[:, sw].clone() if j in js else x.clone() for j, x in enumerate(st));", "s_ = fn(tuple(x.clone() for x in st), sw);")
put("rounds=4, other=24)", "rounds=4, other=96)"); put("in (8, other): ask", "in (8, 24, other): ask"); put("and t // 6 + 1 in (1, rounds)", "and t // 6 + 1 == rounds")
put("def told(x, cell):", """def ex(*js): return lambda z, sw: tuple(x[:, sw].clone() if j in js else x for j, x in enumerate(z))
def sheet(*g):
    def f(z, sw): b = z[4].clone(); assert b.shape[2] == 16; b[:, :, list(g)] = z[4][:, sw][:, :, list(g)]; return (*z[:4], b, *z[5:])
    return f
ONE = os.environ.get('ONE', '1') == '1'; WAYS_ = {'her own': lambda z, sw: z, 'the old two exchanged': ex(1), 'the old two emptied': lambda z, sw: (z[0], torch.zeros_like(z[1]), *z[2:]), 'all sixteen exchanged': ex(4), **({f'sheet {g:2d} exchanged': sheet(g) for g in range(16)} if ONE else {})}
def told(x, cell):""")
if HOME_: put("th[:, E.OFF['bank.trust'][0]] = math.log(.3)", "bt_ = E.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b_}_u300.pt' for b_ in ('4286', '4283', '4284', '4285')]); o0_, o1_ = E.OFF['bank.trust'][:2]; th[:, o0_:o1_] = bt_[[int(q) % 4 for q in c[0].split(',')]][:, o0_:o1_] if c else th[:, o0_:o1_]")
exec(compile(s, 'where_held+sheet', 'exec'))
