"""(lead, 12-30 05:42) What is relived begins from the memory the child really had then, not from an empty one.
Until now every stretch of life that is learnt from was lived over again from an empty memory, 256 looks before (engine.push).  With links that have not moved at all, 26 to 44 looks of a hundred then look like something it would hardly have done (found by two: a blind reader, walls/checks/pairs.json, and life), and the clip throws half of those away on one side.
Family: R2D2, stored state and burn-in (Kapturowski and others 2019).  Nothing is given to the child here: only the lesson is made true.
use(E) puts the changed kernels and the changed push into the engine of THIS process ; START[0] holds the memories (h S S2 bank lately leads) at the first look of every stretch, or None: empty, as it always was.
(seat life, 12-30 07:20: kept_pull.py, made by life_home/make_life11.py: the lesson knows what her ear added to the leaning of her hand (push(.., pull=M T b 4)), and only the brain is pushed.)"""
import inspect
from pathlib import Path
START = [None]
def kernels(src):      # the sheet begins as what lies in its own record at look 0 ; bit 4 of 'rests' (@nofeel): the lesson 'what does a touch feel like' is left out.  12-30 05:39 split.txt: at home, with +news, nearly the whole push (1.975 of 1.992) came from it, four fifths the same way minute after minute ; no act ever listens to that foresight, it is a scaffold of the rearing
    f = 'd[2 * TK + 1 + 2 * a] = 2 * w * (f[a] - 10 * R[row]);'; assert src.count(f) == 1; src = src.replace(f, 'd[2 * TK + 1 + 2 * a] = rests[m] & 4 ? 0.f : 2 * w * (f[a] - 10 * R[row]);')
    for a, c in (('const int* rests, const float* LD, float* DLD) {', 'const int* rests, const float* LD, float* DLD, const float* PL) {'), ('for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc - mx); sm += p[c]; }', 'float ea[4] = {0, 0, 0, 0}; if (rests[m] & 8) for (int c = 0; c < 4; c++) ea[c] = PL[(size_t)row * 4 + c]; for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc + ea[c]); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc + ea[c] - mx); sm += p[c]; }'), ('float k = expf(l[a] * sc - mx - logf(sm) - lp0[row])', 'float k = expf(l[a] * sc + ea[a] - mx - logf(sm) - lp0[row])')): assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, c)
    a = 'for (int i = 0; i < Q * P; i++) S[i] = 0.f;'; assert src.count(a) == 1; return src.replace(a, 'for (int i = 0; i < Q * P; i++) S[i] = SS[(size_t)id * T * Q * P + i];')
def use(E, four=None):
    import rt; here = Path(E.HERE); s = kernels((here / 'learn.cu').read_text()); E.LEARN = rt.build(s, ('-maxrregcount=160',))
    if not E._four: E._four.append(rt.build(s, ('-maxrregcount=160', '-DTK=4')))
    b = (here / 'bank.cu').read_text(); a = 'for (int i = 0; i < Q * CB; i++) S[i] = 0.f; float pw'; assert b.count(a) == 1
    b = b.replace(a, 'for (int i = 0; i < Q * CB; i++) S[i] = on ? SS[((size_t)id * T * GB + g) * Q * CB + i] : 0.f; if (on) R = LR[(((size_t)m * T) * b + life) * GB + g]; float pw')
    for tk in (3, 4): E._bank[tk] = rt.build(b, (f'-DTK={tk}',))
    l = (here / 'lead.cu').read_text(); a = 'for (int i = 0; i < 16; i++) D[i] = 0.f;'; assert l.count(a) == 1; E.LEADS = rt.build(l.replace(a, 'for (int i = 0; i < 16; i++) D[i] = L[(((size_t)m * T) * b + life) * 16 + i];'))
    p = inspect.getsource(E.push)
    for old, new in (('cnt=None):', 'cnt=None, start=None, nofeel=None, pull=None):'), ('((opts & STILL) > 0).int() + 2 * ld_.int(),', '(((opts & STILL) > 0).int() + 2 * ld_.int() + (0 if nofeel is None else 4 * nofeel.int()) + (0 if pull is None else 8)).contiguous(),'), ('LD, DLD, block=128)', 'LD, DLD, (e(1) if pull is None else pull.contiguous()), block=128)'),
        ('HS[:, 0] = 0;', "HS[:, 0] = 0 if start is None else start['h'];"),
        ('q, SS, E = e(M, N, K, Q), e(M, b, T, Q, P), e(M, N, Q);', "q, SS, E = e(M, N, K, Q), e(M, b, T, Q, P), e(M, N, Q); SS[:, :, 0] = 0 if start is None else start['S'];"),
        ('q2, SS2, EE2 = e(M, N, TK, Q), e(M, b, T, Q, P), e(M, N, Q);', "q2, SS2, EE2 = e(M, N, TK, Q), e(M, b, T, Q, P), e(M, N, Q); SS2[:, :, 0] = 0 if start is None else start['S2'];"),
        ('qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB);', "qb, SB, LR = e(M, N, TK, Q), e(M, b, T, GB, Q, PB // GB), e(M, N, GB); SB[:, :, 0] = 0 if start is None else start['bank']; LR.view(M, T, b, GB)[:, 0] = 0 if start is None else start['lately'];"),
        ('lds and LEADS.lead_fwd(', "LD = LD.contiguous(); LD.view(-1)[:0]; (LD.view(M, T, b, 16)[:, 0].copy_(torch.zeros(M, b, 16, device=DEV) if start is None else start['leads']) if lds else None); lds and LEADS.lead_fwd(")):
        assert p.count(old) == 1, (p.count(old), old); p = p.replace(old, new)
    exec(compile(p, 'push_kept', 'exec'), E.__dict__)
def pack(st):      # a living state (J.beat's) -> what START needs ; M copies, n lives
    h, SS, last, led, bank, lately, leads = st; return dict(h=h, S=SS[:, :, :12], S2=SS[:, :, 12:], bank=bank, lately=lately, leads=leads.flatten(2))
