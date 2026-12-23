s = open('flock.py', encoding='utf8').read()
def rep(a, b, c=1):
    global s; assert s.count(a) == c, (s.count(a), a[:90]); s = s.replace(a, b)
rep('import infant2 as I,', 'import infant2 as I, roomsZ, roomsY,')
# the cell lives by the time gone by since its last look
rep('def gru(x, w, b, h):\n    out = []', 'def gru(x, w, b, h, d):\n    out = []')
rep('z = torch.sigmoid(z + q); h = torch.lerp(torch.tanh(c + r * s), h, z)', 'z = torch.sigmoid(z + q).clamp(min=1e-6) ** d[t]; h = torch.lerp(torch.tanh(c + r * s), h, z)')
rep('def fwd(net, p, look, rest, felt, sound, h):', 'def fwd(net, p, look, rest, felt, sound, h, d):')
i = s.index("    if T == 1: xw = "); j = s.index("    c = y[:, -1]\n"); s = s[:i] + "    xw = (torch.bmm(x.flatten(1, 2), p['cell.weight_ih_l0'].transpose(1, 2)) + p['cell.bias_ih_l0'][:, None]).view(M, T, n, 3 * H).transpose(0, 1); y = gru(xw, p['cell.weight_hh_l0'].transpose(1, 2), p['cell.bias_hh_l0'][:, None], h[..., :H], d.transpose(0, 1)[..., None]).transpose(0, 1)\n" + s[j:]
rep("post = torch.tanh(lin(p, 'post', y)) * (1 if net in ('corr', 'unit') else g[..., None] * 2);", "post = torch.tanh(lin(p, 'post', y)); post = post if net in ('corr', 'unit') else post * g[..., None] * 2 * d[..., None]; keep = keep.clamp(min=1e-6) ** d;")
# corr and unit in seconds: the share of the error put right runs with time as forgetting does
rep("        if net in ('corr', 'unit'):\n", "        if net in ('corr', 'unit'):\n            r2 = (pre * pre).sum(3); sh = 2 * g * r2; g = torch.where(sh < .999, (1 - (1 - sh.clamp(max=.999)) ** d) / (2 * r2 + 1e-12), g)      # the share of the error put right in one second is sh; over d seconds 1 - (1 - sh) ** d: never past the whole, two half seconds make one\n")
rep("keep.clamp(min=1e-6).log().cumsum(1)", "keep.clamp(min=1e-30).log().cumsum(1)")
# lives in seconds
rep("def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False):", "def live(net, p, plan, g, hid=False, harm=None, act=False, reset=False, rate=None, L=80):")
rep("Z = [[] for _ in range(11)]", "Z = [[] for _ in range(12)]; gapt = lambda: torch.exp(torch.rand(N, generator=g, device=DEV) * 2.0794 - 1.3863) if rate is None else torch.full((N,), rate, device=DEV); d = torch.ones(N, device=DEV)")
rep("h, lg, v, _ = fwd(net, p, *map(V, ob), h * 0 if reset else h)", "h, lg, v, _ = fwd(net, p, *map(V, ob), h * 0 if reset else h, V(d)); nd = gapt()\n        for w, x in zip(ws, nd[order].split(cut)): w.dt = x\n        ")
rep("        ; lp = lg.reshape", "        lp = lg.reshape")
rep("rw, al, ok.float(), pr.float())): z.append(x)", "rw, al, ok.float(), pr.float(), d)): z.append(x)")
rep("rw[:, None] * 10], 1) * al[:, None]", "rw[:, None] / nd[:, None] * 10], 1) * al[:, None]; d = nd")
rep("look, rest, felt, sound, a, lp0, V, R, M, _, _ = Z; m_, _, n = a.shape;", "look, rest, felt, sound, a, lp0, V, R, M, _, _, dd = Z; m_, L, n = a.shape;")
rep("    for t in reversed(range(L)):\n", "    for t in reversed(range(L)):\n        GAMt = GAM ** dd[:, t + 1] if t + 1 < L else 1.; lamt = lam ** dd[:, t + 1] if t + 1 < L else 1.\n")
rep("+ GAM * nextv * on - V[:, t]; last = d + GAM * lam * last * on", "+ GAMt * nextv * on - V[:, t]; last = d + GAMt * lamt * last * on")
rep("torch.zeros(m_, len(q), HID[net], device=DEV)); lp =", "torch.zeros(m_, len(q), HID[net], device=DEV), dd[:, :, q]); lp =")
# examined at four paces; the worst one counts
i = s.index("def exam("); j = s.index("def gap(")
s = s.replace("QUEUE = os.environ", "PACES = dict(uneven=(None, 80), one=(1., 64), two=(.5, 128), four=(.25, 256))\nQUEUE = os.environ", 1); i = s.index("def exam("); j = s.index("def gap(")
s = s[:i] + '''\
def exam(net, p, kinds, n=1024, seed=880000):
    M = len(next(iter(p.values()))); outs = [{q: {} for q in ('hidden_fed', 'hidden_fed_wiped', 'hidden_fed_alive', 'paces', 'wiped_paces', 'met', 'hidden', 'hidden_alive')} for _ in range(M)]; k = kinds
    for name, hid, reset, fed, paces in (('paces', True, False, True, PACES), ('wiped_paces', True, True, True, PACES), ('met', False, False, False, ['uneven']), ('hidden', True, False, False, ['uneven'])):
        for q in paces:
            I.Base.floor = .2 if fed else 0.; g = torch.Generator(device=DEV).manual_seed(seed); Z = live(net, p, [{k: n}] * M, g, hid, reset=reset, rate=PACES[q][0], L=PACES[q][1]); I.Base.floor = 0.; ok, pr = Z[9], Z[10]; r = (ok * pr).sum((1, 2)) / pr.sum((1, 2)).clamp(min=1); v = Z[8][:, -1].mean(1); del Z
            for m in range(M):
                if fed: outs[m][name][q] = round(float(r[m]), 3)
                else: outs[m][name][k] = round(float(r[m]), 3); outs[m]['hidden_alive'][k] = outs[m]['hidden_fed_alive'][k] = round(float(v[m]), 2)
    for o in outs: o['hidden_fed'][k] = min(o['paces'].values()); o['hidden_fed_wiped'][k] = max(o['wiped_paces'].values())
    return outs
''' + s[j:]
rep("                if len(j['kinds']) > 1: j['share']", "                say('      right by pace', e['paces'], 'lived form', e['met'])\n                if len(j['kinds']) > 1: j['share']")
rep("open('drop.txt')", "open('sdrop.txt')")
open('sflock.py', 'w', encoding='utf8', newline='\n').write(s)
