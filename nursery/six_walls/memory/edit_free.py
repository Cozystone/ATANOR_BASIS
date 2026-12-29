def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('turned.py', [
 ('   T.evening(which, weight)        the day is added to what is to be kept, as weight kinds of childhood out of 16, for the copies in which (bool); the axes are found anew; the size stays"""',
  '''   T.evening(which, weight)        the day is added to what is to be kept, as weight kinds of childhood out of 16, for the copies in which (bool); the axes are found anew; the size stays
   T.state() / T.back(state)       all it has to carry when the child is put off and on again (27 MB a brain); without it every evening is forgotten
12-30 05:45, after the reader's findings (walls/checks/rule.json): a link that childhood never pushed is FREE (the greatest weight), so that a new organ learns from its first day ; until then it had the weight nought and stood still (free=False: as it was ; night/strict keeps its own copy).  The evening adds the day to links that are not part of a matrix too (biases, single rows)."""'''),
 ('def __init__(s, E, n, one, who, damp=.01, long=.3, keep=.99, rho0=.1, top=2.):', 'def __init__(s, E, n, one, who, damp=.01, long=.3, keep=.99, rho0=.1, top=2., free=True):'),
 ("s.CL, s.CR, s.DL, s.DR = Z(0), Z(1), Z(0), Z(1); s.nd = 0", "s.CL, s.CR, s.DL, s.DR = Z(0), Z(1), Z(0), Z(1); s.nd = 0; s.free = free; s.single(sum(int(torch.tensor(z).prod()) if len(z) else 1 for a, b, z in E.OFF.values()) if not hasattr(E, 'SIZE') else E.SIZE, E.DEV)"),
 ("s.F = same(F) / n; s.used = (same(used) > 0).float();", "s.F = same(F) / n; s.used = torch.ones_like(s.F) if free else (same(used) > 0).float();"),
 ("    def weigh(s): s.W = (s.F > 0) / (", "    def single(s, size, dev): o = torch.ones(size, dtype=torch.bool); [o.__setitem__(slice(a, b), False) for a, b, z in s.at]; s.ix = o.nonzero()[:, 0].to(dev); s.DV = torch.zeros(s.M, len(s.ix), device=dev)      # the links that are not part of a matrix\n    def take(s, d): s.outer(d, s.DL, s.DR); s.DV += d[:, s.ix] ** 2; s.nd += 1      # one push of the day\n    KEEP = 'CL CR DL DR L R F W used m v tm w A D DV nd'.split()\n    def state(s): return {k: getattr(s, k) for k in s.KEEP}\n    def back(s, x): [setattr(s, k, v) for k, v in x.items()]\n    def weigh(s): s.W = (1. if s.free else s.F > 0) / ("),
 ("s.w = s.keep * s.w + c; s.outer(d, s.DL, s.DR); s.nd += 1", "s.w = s.keep * s.w + c; s.take(d)"),
 ("        s.nd = 0; s.weigh();", "        s.F[:, s.ix] += which.to(s.F.device).float()[:, None] * weight / 16 * s.DV * rooms / s.nd; s.DV.zero_(); s.nd = 0; s.weigh();")])
edit('nights.py', [
 ("            T.outer(d, T.DL, T.DR); T.nd += 1; j += 1\n", "            T.take(d); j += 1\n"),
 ("def own(file, at, copies, damp=.01, dev='cpu'):", "def own(file, at, copies, damp=.01, dev='cpu', free=True):"),
 ("T.F, T.used = big(A['FT']), big((A['F'] > 0).float());", "T.free = free; T.F = big(A['FT']); T.used = torch.ones_like(T.F) if free else big((A['F'] > 0).float()); T.single(T.F.shape[1], dev);")])
