"""The mouth of the speech seat (mouth/voice6.py) with a longer trace and fewer feelings, against a listener who comes late or goes away.  12-30 05:36, seat na.     python break_mouth2.py home|new LIVES LOOKS SEED        (from mouth, processor)
   a group is MASK/LATE/GAM/LAM: which of the six feelings it has (always | belly | nothing in hand | how loud the name | called lately | touched lately) / looks until the thing comes, or L = nobody listens in the middle third, or N = nobody ever / her trace (now .9 .8)"""
import sys, os; WHERE, N, T, SEED = sys.argv[1:5]; HERE = os.path.abspath('.'); sys.path.insert(0, HERE); import types
v = open('voice6.py', encoding='utf-8').read()
def R(s, a, b, k=1): assert s.count(a) == k, (a, s.count(a)); return s.replace(a, b)
v = R(v, "V = (fv * s.ph).sum(1)", "f, fv = f * s.mask[:, None], fv * s.mask; V = (fv * s.ph).sum(1)"); v = R(v, "s.learns = torch.ones(n, device=dev)", "s.learns = torch.ones(n, device=dev); s.mask = torch.ones(n, 6, device=dev); s.GAM, s.LAM = torch.full((n,), .9, device=dev), torch.full((n,), .8, device=dev)"); v = R(v, "s.GAM * s.LAM * s.ec", "(s.GAM * s.LAM)[:, None] * s.ec"); v = R(v, "s.GAM * s.LAM * s.ea", "(s.GAM * s.LAM)[:, None] * s.ea")
mod = types.ModuleType('voice6'); exec(compile(v, 'voice6', 'exec'), mod.__dict__); sys.modules['voice6'] = mod
c = open('cry.py', encoding='utf-8').read(); c = R(c, "HERE = os.path.dirname(os.path.abspath(__file__))", f"HERE = {HERE!r}")
c = R(c, "if 'still' in row: m_.learns[row['still']] = 0.", """if 'still' in row: m_.learns[row['still']] = 0.
DL = torch.zeros(n, dtype=torch.long, device=DEV); BUF = []; GONE = torch.zeros(n, dtype=torch.bool, device=DEV); NONE = GONE.clone()
for k, r in row.items():
    if '/' in k:
        a_, b_, c_, d_ = k.split('/'); m_.mask[r] = torch.tensor([float(x) for x in a_], device=DEV); m_.GAM[r], m_.LAM[r] = float(c_), float(d_)
        if b_ == 'L': GONE[r] = True
        elif b_ == 'N': NONE[r] = True
        else: DL[r] = int(b_)""")
c = R(c, "    if 'left' in row and", "    w.list = w.list & ~NONE\n    if T // 3 <= t < 2 * T // 3: w.list = w.list & ~GONE\n    if 'left' in row and")
c = R(c, "    gain = w.step(vl, yl.flatten(1)) if TWO", "    BUF.append((vl.clone(), yl.clone())); BUF = BUF[-16:]\n    if bool(DL.any()): q_ = (len(BUF) - 1 - DL); ok_ = (q_ >= 0).float(); vs, ys = torch.stack([x for x, _ in BUF]), torch.stack([y for _, y in BUF]); vl, yl = vs[q_.clamp(min=0), i] * ok_[:, None], ys[q_.clamp(min=0), i]\n    gain = w.step(vl, yl.flatten(1)) if TWO")
c = R(c, "f'cry_{WHERE}_{SEED}.json'", "f'../na_check/mouth_{TAG}.json'"); c = R(c, "torch.save(dict(voice=m_.keep()", "0 and torch.save(dict(voice=m_.keep()"); say_ = print
G_ = os.environ.get('SETS', ','.join(f'{m}/{d}/{t}' for m in ('111111', '110000') for t in ('.9/.8', '.97/.95') for d in ('0', '5', '10', 'L', 'N')))
os.environ['GROUPS'] = G_; sys.argv = ['x', WHERE, N, T, SEED]; ns = {'__name__': 'cry', 'TAG': f'2_{WHERE}_{SEED}', 'print': lambda *a, **k: None}; exec(compile(c, 'cry', 'exec'), ns); O = ns['OUT']; say_(f'== {WHERE}, {N} lives a group, {T} looks, seed {SEED}, {ns["time"].time() - ns["t0"]:.0f} s   (first twelfth -> a third -> two thirds -> last twelfth)')
keys = (('hungry in arms', 'in arms, belly under .4'), ('full in arms', 'in arms, belly over .7'), ('within reach', 'calls a look within reach'), ('belly in arms', 'belly in arms'), ('first call right', 'first call names the food'))
for G in G_.split(','): say_(f'   {G:18s}', ' | '.join(a + ' ' + ' -> '.join('%.2f' % (O[j][k][G] or 0) for j in (0, 3, 7, 11)) for a, k in keys), '| six', ns['W'][G], flush=True)
