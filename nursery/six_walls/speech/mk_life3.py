"""makes kinds_life3.py out of kinds_life2.py: harder homes, by words in the way's name.   cross: what she hears at a touch is a true name too, but of the OTHER half of the look (food goes by one property, the word by another ; told words are then any of the six) | third: every third name is another thing's | few: only every fourth touch is named"""
s = open('kinds_life2.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("deal = lambda: others[np.arange(N)[:, None], rs.rand(N, KT).argsort(1)]", "dl = [None]\ndef deal(): dl[0] = rs.rand(N, KT).argsort(1); return others[np.arange(N)[:, None], dl[0]]")
one("GUESS = has('law'), has('looks'), has('loose'), has('deaf'), has('note'), has('guess')", "GUESS = has('law'), has('looks'), has('loose'), has('deaf'), has('note'), has('guess'); CROSS, THIRD, FEW = has('cross'), has('third'), has('few')")
one("say = np.where(LOOSE & (say >= 0), any_, say);", "z1, z2 = same(rs.rand(N)), same(rs.rand(N)); say = np.where(CROSS & (say >= 0), np.where(lamp, any_, metO), say); say = np.where(THIRD & (say >= 0) & (z1 < 1 / 3), any_, say); say = np.where(FEW & ~lamp & (z2 > .25), -1, say); say = np.where(LOOSE & (say >= 0), any_, say);")
one("met = np.where(a < 3, tab[i, np.minimum(a, 2)], -1); fed", "met = np.where(a < 3, tab[i, np.minimum(a, 2)], -1); metO = np.where(met >= 0, O6[i, np.maximum(met, 0)], 0); fed")
one("new6 = same(look(kinds, deal()));", "new6 = same(look(kinds, deal())); O6 = np.where(ch[:, None], same(dl[0]), O6);")
one("X6 = same(look(kinds, deal()))\nh_ = 0", "X6 = same(look(kinds, deal())); O6 = same(dl[0])\nh_ = 0"); one("global kinds, others, word, X6, shape_is", "global kinds, others, word, X6, O6, shape_is"); one("PARTS = HOMES; w_on", "metO = np.zeros(n, int); PARTS = HOMES; w_on"); one("\nfor t in range(T + 1):", "\nO6 = same(dl[0])\nfor t in range(T + 1):")
one('f"mouth/klife2_{BRAIN}_{SEED}', 'f"mouth/klife3_{BRAIN}_{SEED}')
open('kinds_life3.py', 'w', encoding='utf-8').write(s)
