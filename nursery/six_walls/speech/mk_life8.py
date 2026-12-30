"""makes kinds_life8.py out of kinds_life7.py: PAIR=1: kinds of two faces (ga's breaking, 12-30 10:56): three values of one face by two of another ; the other half of a look is dealt anew as ever.  The function `pairs` is ga's."""
s = open('kinds_life7.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("shape_is = np.arange(N) % 2 == 1; TURN", '''PAIR = E('PAIR', '0') == '1'
def pairs(r): f = lambda m: (lambda a0, st: np.stack([np.stack([np.cos(a0 + st * j), np.sin(a0 + st * j)], 1) for j in range(m)], 1))(r.rand(N) * 6.283, 6.283 / m); a, b = f(3), f(2); return np.stack([np.concatenate([a[:, j // 2], b[:, j % 2]], 1) / 2 ** .5 for j in range(6)], 1)
shape_is = np.arange(N) % 2 == 1; TURN''')
one("kinds, others = apart(rs, KT, .5), apart(rs, KT, .5); word = same(rs.rand(N, 12).argsort(1))      # her six", "kinds, others = pairs(rs) if PAIR else apart(rs, KT, .5), apart(rs, KT, .5); word = same(rs.rand(N, 12).argsort(1))      # her six")
one("k, o = apart(rs, 3, .5, kinds), apart(rs, 3, .5, others)", "k, o = pairs(rs)[:, [0, 1, 5]] if PAIR else apart(rs, 3, .5, kinds), apart(rs, 3, .5, others)")
one("kinds, others, word = apart(rs, KT, .5), apart(rs, KT, .5), same(", "kinds, others, word = pairs(rs) if PAIR else apart(rs, KT, .5), apart(rs, KT, .5), same(")
s = s.replace('mouth/klife7_', 'mouth/klife8_'); one("teachers weighed by their spread {NORM} |", "teachers weighed by their spread {NORM}, kinds of two faces {PAIR} |")
open('kinds_life8.py', 'w', encoding='utf-8').write(s)
