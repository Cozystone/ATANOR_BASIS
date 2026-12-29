"""(seat 기억, 12-30 07:35) What the ear added to the leaning of her hand is in the lesson, and only the brain is pushed (the seat of life's kept_pull.py of 07:20, here for the board of pairs): kept_board.py, join_flock3.py, join_life2.py.  With no pull handed over nothing is other than before.      python edit_pull.py"""
import shutil, os
L = 'WORK/nursery/night/live/'; ME = 'WORK/memory_seat/'
def edit(name, pairs):
    p = L + name; s = open(p, encoding='utf-8').read(); b = ME + name[:-3] + '_before_pull.py'; os.path.exists(b) or shutil.copy(p, b)
    for a, c in pairs: assert s.count(a) == 1, (name, s.count(a), a[:120]); s = s.replace(a, c)
    compile(s, name, 'exec'); open(p, 'w', encoding='utf-8', newline='\n').write(s); print(name, 'written')
edit('kept_board.py', [
    ("s = kept_engine.kernels((here / 'learn.cu').read_text()); E.LEARN", "s = pulled(kept_engine.kernels((here / 'learn.cu').read_text())); E.LEARN"),
    ("('FT=None):', 'FT=None, start=None, nofeel=None):')", "('FT=None):', 'FT=None, start=None, nofeel=None, pull=None):'), ('LD, DLD, block=128)', 'LD, DLD, (e(1) if pull is None else pull.contiguous()), block=128)')"),
    ("+ (0 if nofeel is None else 4 * nofeel.int())).contiguous(),')", "+ (0 if nofeel is None else 4 * nofeel.int()) + (0 if pull is None else 8)).contiguous(),')"),
    ("def use(E, J):\n", '''def pulled(src):      # (12-30 07:35, after life_home/kept_pull.py) push(.., pull=copies x looks x lives x 4): what her ear added to the leaning of the hand at that look ; it counts in the chance of the act, and only the brain is pushed
    for a, c in (('const int* rests, const float* LD, float* DLD) {', 'const int* rests, const float* LD, float* DLD, const float* PL) {'),
        ('for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc - mx); sm += p[c]; }', 'float ea[4] = {0, 0, 0, 0}; if (rests[m] & 8) for (int c = 0; c < 4; c++) ea[c] = PL[(size_t)row * 4 + c]; for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc + ea[c]); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc + ea[c] - mx); sm += p[c]; }'),
        ('float k = expf(l[a] * sc - mx - logf(sm) - lp0[row])', 'float k = expf(l[a] * sc + ea[a] - mx - logf(sm) - lp0[row])')): assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, c)
    return src
def use(E, J):
''')])
edit('join_flock3.py', [
    ("CHANCES, HAND = os.environ.get('CHANCES') == '1', os.environ.get('HAND') == '1';", "CHANCES, HAND, PULL = [os.environ.get(x) == '1' for x in ('CHANCES', 'HAND', 'PULL')];"),
    ("what the learner is told as the chance of an act is the chance her BRAIN gave it: what the ear added to the leaning of the hand is no link of hers)", "PULL=1: the learner is told the chance the act really had, and what the ear added to the leaning of the hand, which is no link of hers ; the chances of all four acts (CHANCES=1, for the night) are her brain's own)"),
    ("ol.gather(1, L.a[:, None])[:, 0], letter", "L.lpa if PULL else ol.gather(1, L.a[:, None])[:, 0], letter"),
    ("*([ol.exp()] if CHANCES else [])", "*([L.lg - L.own_lg] if PULL else []), *([ol.exp()] if CHANCES else [])")])
edit('join_life2.py', [
    ("**({'FT': k[11]} if len(k) > 11 else {}))", "**({'FT': k[11]} if len(k) > 11 else {}), **({'pull': k[12]} if len(k) > 12 else {}))"),
    ("CH4 = 4 if bool(nightly.any()) else 0;", "CH4 = 4 if bool(nightly.any()) else 0; PL4 = 4 if 'flock3' in os.environ.get('WALKER', '') else 0; os.environ['PULL'] = '1' if PL4 else '0';"),
    ("def relive(p, X, st, FT):", "def relive(p, X, st, FT, PL=None):"),
    ("(lg.reshape(m, n, A).log_softmax(2), v.reshape(m, n), fo.reshape(m, n, A))", "((lg.reshape(m, n, A) + (0 if PL is None else PL[:, t])).log_softmax(2), v.reshape(m, n), fo.reshape(m, n, A))"),
    ("X, a, lp, ad, ret, R, mk, hd, last, EL, EW, FT = [x[:, :, -1:].contiguous() for x in Z]", "X, a, lp, ad, ret, R, mk, hd, last, EL, EW, FT, *PL = [x[:, :, -1:].contiguous() for x in Z]"),
    ("of = lambda st: relive(E.named(who), X, st, FT)[0]", "of = lambda st: relive(E.named(who), X, st, FT, *PL)[0]"),
    ("T = min(T, X.shape[1]); c = lambda x: x[:1, :T, :1].contiguous(); z = [c(x) for x in Z]; z[6] = torch.ones_like(z[6]); s0 = {k: v[:1, :1].contiguous() for k, v in S.items()}; out = []", "T = min(T, X.shape[1]); i0, j0 = divmod(int(Z[12][:, :T].abs().sum((1, 3)).argmax()), X.shape[2] if len(Z) < 13 else Z[12].shape[2]) if len(Z) > 12 else (0, 0); c = lambda x: x[i0:i0 + 1, :T, j0:j0 + 1].contiguous(); z = [c(x) for x in Z]; z[6] = torch.ones_like(z[6]); s0 = {k: v[i0:i0 + 1, j0:j0 + 1].contiguous() for k, v in S.items()}; out = []; len(z) > 12 and print(f'   what the ear added to the hand is in the lesson: copy {i0}, stretch {j0}, looks with a pull {int((z[12].abs().sum(3) > 0).sum())} of {T}, the largest {float(z[12].abs().max()):.1f}', flush=True)"),
    ("card = E.named(push(th[:1], z, opts[:1], cnt=torch.full((1,), float(T), device=DEV), start=s_))", "card = E.named(push(th[i0:i0 + 1], z, opts[i0:i0 + 1], cnt=torch.full((1,), float(T), device=DEV), start=s_))"),
    ("for k, v in E.named(th[:1]).items()}; L_, V_, F_ = relive(ps, z[0], living(s0) if s_ else J.fresh(1, 1, opts=OP), z[11])", "for k, v in E.named(th[i0:i0 + 1]).items()}; L_, V_, F_ = relive(ps, z[0], living(s0) if s_ else J.fresh(1, 1, opts=OP), *z[11:13])"),
    ("*((q[..., 59:q.shape[-1] - CH4].contiguous(),) if FOOD else ()))", "*((q[..., 59:q.shape[-1] - CH4 - PL4].contiguous(),) if FOOD else ()), *((q[..., q.shape[-1] - CH4 - PL4:q.shape[-1] - CH4].contiguous(),) if PL4 else ()))")])
