"""(seat 기억, 12-30 06:25) What is relived begins from the memory the child really had then: the lead's kept_engine.py (12-30 05:42), for na's board of pairs (GIFTDIR=pair_one or pair_learn, PAIRS=1 SHEETS=16 FOOD=1).  Nothing is given to the child here: only the lesson is made true.
use(E, J)   puts the changed kernels and the changed push into the engine of THIS process: E.push(..., start=None, nofeel=None)
            start: what pack(st) gives, each M x lives x ..  (None: empty, as it always was) ; nofeel (M, bool): the lesson 'what does a touch feel like' is left out (the lead, 05:39)
met(J)      na's letting go asks what was foretold of the thing that was MET, not of the one the hand was sent to (memory's second name of 06:12: a hand that slips then no longer makes her let go in vain)
The board (what lies on the patches) begins as something that had been written once, long before: it fades with all the rest, every touch is surprised only by what it did not yet say, and it answers beside what is written in this stretch.  So it stays one solve, and no push flows into what lay there before.
The trust in every voice and how much was let go are told by the life as it was lived (FT), as before."""
import ast, sys
from pathlib import Path
import torch
from torch.nn import functional as f_
sys.path.append(str(Path(__file__).resolve().parent.parent / 'calm')); import kept_engine
def source(name):      # the gift's own text (the loader compiles it under another file's name, so inspect would read the wrong one)
    import gift; t = (gift.G / 'engine.py').read_text(encoding='utf-8'); n = [x for x in ast.parse(t).body if isinstance(x, ast.FunctionDef) and x.name == name]; assert len(n) == 1, name; return ast.get_source_segment(t, n[0])
def pack(st, J):      # a living state (J.beat's) -> what a stretch needs that begins at the next look
    h, SS, last, led, bank, all5, leads = st; kd, o = J.K * J.D, J.O1 + J.GV; m, n = h.shape[:2]; return dict(h=h, S=SS[:, :, :J.Q], S2=SS[:, :, J.Q:], bank=bank, leads=leads.flatten(2), lamp=last[..., kd:kd + 1], sound=last[..., kd + 1:kd + 1 + J.W], echo=all5[..., o:o + J.W], board=all5[..., o + J.W:o + J.W + J.Q * J.CUT[-1]].reshape(m, n, J.Q, J.CUT[-1]))
def board_of(J):
    A, K, D, Q, W, PAT, CUT, LOUDP = J.A, J.K, J.D, J.Q, J.W, J.PAT, J.CUT, J.LOUDP
    def board(start, JL, X, tau, pace, EL, left=None):      # na's board (pair_one/engine.py) with a first content ; left None: nothing was let go (pair_learn)
        assert not any('C' in x for x in PAT), 'learning with the sense of being called is not written yet'; M, T, b = X.shape[:3]; X = X.transpose(1, 2).float(); t_ = lambda x: x.reshape(M, T, b, -1).transpose(1, 2); unit = lambda x: x / (x.square().sum(-1, keepdim=True) + .01).sqrt(); at0 = lambda k, w: (torch.zeros(M, b, w, device=X.device) if start is None else start[k].float()).view(M, b, 1, w); back = lambda x, first: torch.cat([first, x[:, :, :-1]], 2)
        snd, lam, felt = X[..., 24:32], X[..., 33:34], X[..., 34:51]; rest = felt[..., D + K:D + K + 1]; s1 = unit(back(snd, at0('sound', W))); lt = back(lam, at0('lamp', 1)); touch = dict(L=torch.cat([unit(felt[..., :D]), rest], -1), P=torch.cat([felt[..., D:D + K], rest], -1), A=torch.cat([lt, 1 - lt], -1), S=s1, E=back(s1, unit(at0('echo', W))), N=unit(snd))
        z = torch.zeros(M, b, T, 1, device=X.device); lk = torch.cat([unit(X[..., :24].reshape(M, b, T, K, D)), torch.zeros(M, b, T, K, 1, device=X.device)], -1); ask = dict(L=torch.cat([lk, f_.one_hot(torch.tensor([D]), D + 1).float().to(X.device).expand(M, b, T, 1, D + 1)], 3), P=torch.eye(A, device=X.device).expand(M, b, T, A, A), A=torch.cat([lam, 1 - lam], -1), S=unit(snd), E=s1, N=unit(snd))
        TT = {c: touch[c] @ touch[c].transpose(2, 3) for c in touch}; TA = {c: torch.einsum('mbtkc,mbsc->mbtks', ask[c], touch[c]) if ask[c].dim() == 5 else (ask[c] @ touch[c].transpose(2, 3))[:, :, :, None] for c in ask}
        lg, post = t_(JL[..., :2]), torch.tanh(t_(JL[..., 2:])); on = t_(EL.reshape(M, T * b, 1)); go = torch.zeros_like(on) if left is None else left.transpose(1, 2)[..., None].clamp(min=1e-30).log(); out = 0.; low = torch.ones(T, T, device=X.device).tril()
        for v, x in enumerate(PAT):
            G, H_ = 1., 1.
            for c in x: G, H_ = G * TT[c], H_ * TA[c]
            ck = (f_.logsigmoid(lg[..., 1:] + pace[:, 1, v].view(M, 1, 1, 1)) * on + go).cumsum(2); w = 2 * (1 - (on * f_.logsigmoid(-lg[..., :1] - pace[:, 0, v].view(M, 1, 1, 1))).exp()); fade = (ck - ck.transpose(2, 3)); was = torch.cat([torch.zeros_like(ck[:, :, :1]), ck[:, :, :-1]], 2) + go      # was: how much of what lay there at the head is left when look t is about to be written
            new = post
            if start is not None:
                S0 = start['board'][..., CUT[v]:CUT[v + 1]].float(); u, a = touch[x[0]], ask[x[0]]
                for c in x[1:]: u = (u[..., None] * touch[c][..., None, :]).flatten(-2); a = ((a if a.dim() == 5 else a[:, :, :, None])[..., None] * (ask[c] if ask[c].dim() == 5 else ask[c][:, :, :, None])[..., None, :]).flatten(-2)
                a = a if a.dim() == 5 else a[:, :, :, None]; new = post - was.exp() * torch.einsum('mbqc,mbtc->mbtq', S0, u); out = out + tau[..., v].transpose(1, 2)[..., None, None] * ck.exp()[..., None] * torch.einsum('mbqc,mbtkc->mbtkq', S0, a)
            before_ = (torch.cat([torch.zeros_like(fade[:, :, :1]), fade[:, :, :-1]], 2) + go).clamp(max=0).exp() * low.tril(-1); e = torch.linalg.solve_triangular(torch.eye(T, device=X.device) + before_ * w.transpose(2, 3) * G, new, upper=False, unitriangular=True)
            out = out + tau[..., v].transpose(1, 2)[..., None, None] * ((fade.clamp(max=0).exp() * low * w.transpose(2, 3))[:, :, :, None] * H_ @ e[:, :, None])
        return (out * 3 ** .5 * LOUDP).transpose(1, 2).reshape(M, T * b, K + 1, Q)
    return board
def pulled(src):      # (12-30 07:35, after life_home/kept_pull.py) push(.., pull=copies x looks x lives x 4): what her ear added to the leaning of the hand at that look ; it counts in the chance of the act, and only the brain is pushed
    for a, c in (('const int* rests, const float* LD, float* DLD) {', 'const int* rests, const float* LD, float* DLD, const float* PL) {'),
        ('for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc - mx); sm += p[c]; }', 'float ea[4] = {0, 0, 0, 0}; if (rests[m] & 8) for (int c = 0; c < 4; c++) ea[c] = PL[(size_t)row * 4 + c]; for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc + ea[c]); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc + ea[c] - mx); sm += p[c]; }'),
        ('float k = expf(l[a] * sc - mx - logf(sm) - lp0[row])', 'float k = expf(l[a] * sc + ea[a] - mx - logf(sm) - lp0[row])')): assert src.count(a) == 1, (src.count(a), a); src = src.replace(a, c)
    return src
def use(E, J, pull=False):      # pull=True: the push takes what the ear added (pull=..) ; False: everything as it was before 07:35
    if any('~' in x for x in J.PAT): import sys; from give_push import fold_kept; fold_kept(sys.modules[__name__], J)      # (12-30 07:20) na's folded voices (three senses together, GIFTDIR=pair_push): their cells are laid out here too ; with her ten voices of two nothing is changed
    import gift, rt; here = Path(E.HERE); s = kept_engine.kernels((here / 'learn.cu').read_text()); s = pulled(s) if pull else s; E.LEARN = rt.build(s, ('-maxrregcount=160',))
    if not E._four: E._four.append(rt.build(s, ('-maxrregcount=160', '-DTK=4')))
    b = (gift.G / 'bank.cu').read_text(encoding='utf-8'); a = 'for (int i = 0; i < Q * CB; i++) S[i] = 0.f; float pw'; assert b.count(a) == 1; b = b.replace(a, 'for (int i = 0; i < Q * CB; i++) S[i] = on ? SS[((size_t)id * T * GB + g) * Q * CB + i] : 0.f; float pw')
    assert E.GV > 16 and not getattr(J, 'AWAKE', 0), 'made for the board: how much every voice was heard must be told by the life, and be the same for every choice'; E._bank.clear(); E._bank.update({tk: rt.build(b, (f'-DTK={tk}', f'-DGB={E.GB}', '-DGIVEN')) for tk in (3, 4)})
    l = (here / 'lead.cu').read_text(); a = 'for (int i = 0; i < 16; i++) D[i] = 0.f;'; assert l.count(a) == 1; E.LEADS = rt.build(l.replace(a, 'for (int i = 0; i < 16; i++) D[i] = L[(((size_t)m * T) * b + life) * 16 + i];'))
    p = source('push'); E.board_kept = board_of(J)
    if pull:
        for old, new in ((' clip, FIRM, DZU, DZK, DO, ((opts & STILL) > 0).int() + 2 * ld_.int(), LD, DLD, block=128)', ' clip, FIRM, DZU, DZK, DO, ((opts & STILL) > 0).int() + 2 * ld_.int(), LD, DLD, (e(1) if pull is None else pull.contiguous()), block=128)'),): assert p.count(old) == 1, (p.count(old), old); p = p.replace(old, new)
    for old, new in (('FT=None):', 'FT=None, start=None, nofeel=None, pull=None):'), ('((opts & STILL) > 0).int() + 2 * ld_.int(),', '(((opts & STILL) > 0).int() + 2 * ld_.int() + (0 if nofeel is None else 4 * nofeel.int()) + (0 if pull is None else 8)).contiguous(),'),
        ('HS[:, 0] = 0;', "HS[:, 0] = 0 if start is None else start['h'];"),
        ('q, SS, E = e(M, N, K, Q), e(M, b, T, Q, P), e(M, N, Q);', "q, SS, E = e(M, N, K, Q), e(M, b, T, Q, P), e(M, N, Q); SS[:, :, 0] = 0 if start is None else start['S'];"),
        ('q2, SS2, EE2 = e(M, N, TK, Q), e(M, b, T, Q, P), e(M, N, Q);', "q2, SS2, EE2 = e(M, N, TK, Q), e(M, b, T, Q, P), e(M, N, Q); SS2[:, :, 0] = 0 if start is None else start['S2'];"),
        ("pc, tu = p['bank.pace'].contiguous(),", "SB[:, :, 0] = 0 if start is None else start['bank']; pc, tu = p['bank.pace'].contiguous(),"),
        ('BO = board(', 'BO = board_kept(start, '),
        ('lds and LEADS.lead_fwd(', "LD = LD.contiguous(); (LD.view(M, T, b, 16)[:, 0].copy_(torch.zeros(M, b, 16, device=DEV) if start is None else start['leads']) if lds else None); lds and LEADS.lead_fwd(")):
        assert p.count(old) == 1, (p.count(old), old); p = p.replace(old, new)
    exec(compile(p, 'push_kept_board', 'exec'), E.__dict__)
def met(J):
    let = J.let_go; A, D = J.A, J.D
    def let_go(p, Fe, Pd, felt, did, late): F = felt.clone(); F[..., D + A:D + 2 * A] = felt[..., D:D + A]; return let(p, Fe, Pd, F, did, late)
    J.let_go = let_go
