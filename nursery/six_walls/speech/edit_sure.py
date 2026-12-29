import ast, os
f = 'load_np.py'; s = open(f, encoding='utf-8').read()
def r(a, b, k=1):
    global s; assert s.count(a) == k, (a[:90], s.count(a)); s = s.replace(a, b)
r("PRICE=.02: what a word costs, in wholeness", "SURE=.05 (seat maker's sheet, maker/ear/sheet.py, 12-30): the sheet is written as much as it does not know yet, and nothing fades; what was just heard is a little (SURE) less sure again.  Without it: a fifth at every hearing, and KEEPQ      ... PRICE=.02: what a word costs, in wholeness")
r("QE = (QE * KQ_ + ((raw_ - (QE @ uq[..., None])[..., 0]) * (FQ_ * others * tch * EAR * ~(lamp & NOLIT) * fits(snd))[:, None])[..., None] * uq[:, None]).astype(f32);", "QE = lay(raw_ - (QE @ uq[..., None])[..., 0], uq, others * tch * EAR * ~(lamp & NOLIT) * fits(snd));")
r("def fits(y):", """def lay(er, u, w):      # er, how the sound differs from what the sheet holds there; w, how freely it may be laid
    if not SURE: return (QE * KQ_ + (er * (FQ_ * w)[:, None])[..., None] * u[:, None]).astype(f32)
    Pu = (PQ @ u[..., None])[..., 0]; g = Pu / (1 + (u * Pu).sum(1, keepdims=True)); PQ[:] = PQ - (w[:, None] * g)[..., None] * Pu[:, None] + (SURE * w)[:, None, None] * u[..., None] * u[:, None]; return (QE + (er * w[:, None])[..., None] * g[:, None]).astype(f32)
def fits(y):""")
r("RULEE, BODYE, TRUST, TRS, TG =", "SURE = float(E('SURE', 0)); PQ = np.repeat(np.eye(81, dtype=f32)[None], n, 0) if SURE else None; RULEE, BODYE, TRUST, TRS, TG =")
ast.parse(s); open('load_np_try.py', 'w', encoding='utf-8', newline='\n').write(s); print('ok')
