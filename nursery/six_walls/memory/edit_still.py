def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('nights.py', [
 ("def night(J, OP, named, th, T, dream, steps=60, rate=3e-4, which=None, walk=None):", "def night(J, OP, named, th, T, dream, steps=60, rate=3e-4, which=None, walk=None, still=None):      # still (copies x links, bool): links that are not to be moved by the night"),
 ("miss.sum(), leaf)\n        far.append(", "miss.sum(), leaf); d = d if still is None else d.masked_fill(still, 0.)\n        far.append(")])
t = open('one_life.py', encoding='utf-8', newline='').read()
def put(a, b, n=1):
    global t; assert t.count(a) == n, (t.count(a), a[:90]); t = t.replace(a, b)
put("  dreamK*x     the same in the true rooms", "  ..@still     the core's own links (cell.*) stand still while living, all the rest learns ; ..@nstill  the same by night (12-30 06:20: all that a day costs of coming-when-called sat there)\n  dreamK*x     the same in the true rooms")
put("AT_ONCE = int(os.environ.get('AT_ONCE', 0))", "CORE = torch.zeros(1, th.shape[1], dtype=torch.bool, device=DEV); [CORE.__setitem__((slice(None), slice(*E.OFF[k][:2])), True) for k in E.OFF if k.startswith('cell.')]; FROZEN, NFROZEN, BORN = has('@still')[:, None] & CORE, has('@nstill')[:, None] & CORE, th.clone()\nAT_ONCE = int(os.environ.get('AT_ONCE', 0))")
put("NSTEPS, NRATE, which=nightly, walk=WALK)", "NSTEPS, NRATE, which=nightly, walk=WALK, still=NFROZEN if bool(NFROZEN.any()) else None)")
open('one_life.py', 'w', encoding='utf-8', newline='').write(t)
