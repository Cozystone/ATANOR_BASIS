"""makes kinds_life6.py out of kinds_life5.py: `fade`: the quick sheet pales a little at every touch (.95), nobody says that a home is new to it.  Also keeps every child's eye at every door (npz) for the test of the night."""
s = open('kinds_life5.py', encoding='utf-8').read()
def one(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b)
one("ONEW = has('onew'); ONE = has('one') | ONEW", "ONEW = has('onew'); ONE = has('one') | ONEW; PALE = has('fade')")
one("B['N'] = B['N'] + .8 * er[:, :, None] * z[:, None]", "B['N'] = np.where((PALE & gs)[:, None, None], .95, 1.) * B['N'] + .8 * er[:, :, None] * z[:, None]")
one("RES = {}; cp = ", "EYES = {}; RES = {}; cp = "); one("    if t in AGES: exam(t)\n", "    if t in AGES: exam(t); EYES[t] = B['L'].astype(f32).copy()\n")
one('f"mouth/klife5_{BRAIN}_{SEED}', 'f"mouth/klife6_{BRAIN}_{SEED}')
s += "\nnp.savez_compressed(S_ + f\"mouth/klife6_{BRAIN}_{SEED}{E('TAG', '')}_eyes.npz\", eyes=np.stack([EYES[a] for a in AGES]), ways=np.array(WAYS), lives=N, dice=SEED, birth=BRAIN)\n"
open('kinds_life6.py', 'w', encoding='utf-8').write(s)
