"""makes kinds_life4.py out of kinds_life3.py: every teacher of the eye is weighed by its own usual spread (NORM=1): a name is of size one by its make ; a taste is counted in units of how much tastes have varied in her life so far (slow, .02 a touch).  No number is chosen for how much a meal weighs."""
s = open('kinds_life3.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("1.4 * fl[:, 8:9] / 3], 1) - np.einsum('nqd,nd->nq', B['N'], z)) * hear", "(fl[:, 8:9] / 3 / np.sqrt(np.maximum(B['tv'], .02))[:, None] if NORM else 1.4 * fl[:, 8:9] / 3)], 1) - np.einsum('nqd,nd->nq', B['N'], z)) * hear")
one("    gs = GUESS & tch\n" if s.count("    gs = GUESS & tch\n") else "gs = GUESS & tch\n", "gs = GUESS & tch; ta = fl[:, 8] / 3; dm = ta - B['tm']; B['tm'] = B['tm'] + .02 * dm * tch; B['tv'] = B['tv'] + .02 * (dm * dm - B['tv']) * tch\n")
one("N=np.zeros((n, 9, 8)))      # all she carries", "N=np.zeros((n, 9, 8)), tm=np.full(n, .2), tv=np.full(n, .16))      # all she carries")
one("float(E('BACK', 0))", "float(E('BACK', 0)); NORM = E('NORM', '1') == '1'"); one("worth of telling kept {KEEPW} |", "worth of telling kept {KEEPW}, teachers weighed by their spread {NORM} |")
one('f"mouth/klife3_{BRAIN}_{SEED}', 'f"mouth/klife4_{BRAIN}_{SEED}')
open('kinds_life4.py', 'w', encoding='utf-8').write(s)
