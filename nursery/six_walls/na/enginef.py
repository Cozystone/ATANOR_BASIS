# fast9/engine.py with one change (seat na, 12-30): how far each sheet of the joined memory is trusted is not reckoned in the push from its foresight of the whole thought, but taken as lived: FT (M T n 16), how badly each sheet foretold the food up to that look.  bank.trust[0] is now the sharpness on that.
import types, fast9_path
_s = open(fast9_path.P / 'engine.py', encoding='utf-8').read()
def _r(a, b, k=1):
    global _s; assert _s.count(a) == k, (a[:70], _s.count(a)); _s = _s.replace(a, b)
_r("rt.build((HERE / 'bank.cu').read_text(), (f'-DTK={tk}',))", "rt.build(_patched((HERE / 'bank.cu').read_text()), (f'-DTK={tk}',))")
_r("_bank = {}\n", "_bank = {}\ndef _patched(s): a = 'LR[row * GB + g] = R; SL[l][g] = pr - sh * R;'; assert s.count(a) == 1; return s.replace(a, 'SL[l][g] = pr - sh * LR[row * GB + g];')\nFOOD = [None]\n")
_r("def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, opts, clip=.2, con=None, cnt=None):", "def push(th, X, a, lp0, adv, ret, R, mk, hand, last, EL, EW, FT, opts, clip=.2, con=None, cnt=None):")
_r("qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB);", "qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), FT.reshape(M, N, GB).float().contiguous();")
_r("X, a, LP, V, R, mk, _, hand, DT, FE = Z; M, T, n = a.shape; last =", "X, a, LP, V, R, mk, _, hand, DT, FE, FT = Z; M, T, n = a.shape; last =")
_r("for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW)]", "for x in (X, a, LP, adv, ret, FE, mk, hand, last, EL, EW, FT)]", 2)
E = types.ModuleType('engine_food'); E.__file__ = str(fast9_path.P / 'engine.py'); exec(compile(_s, 'enginef', 'exec'), E.__dict__)
