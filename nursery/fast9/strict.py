"""The readings that stand beside the lines of gate 3 (E31, 12-25 01:36, written before the scores): what no plain habit can pass.
   PYTHONUTF8=1 python fast/strict.py N SHEET OPTS FILE [FILE ..]
K  longest unseen of the five taken (last shown 9 beats ago, beats 17+) minus real things taken in brand-new pairs     must exceed .50 (remembering only the last four: 0; one worth line: at most .45); after it, the same by the pair's place in the list, worst of the five; and the same counted only while the belly is .4 or more (at the brink a guess costs nothing in the fed exam, so taking the unknown there is no sign of not knowing; seen at u1000 before it was written)
K2 asked only about the two pairs unseen longest (shown 7 and 9 beats ago) and brand-new ones, half and half                 must exceed .65 (remembering one, two or three pairs: .50)
R4 beats where the lamp has just switched, split by lamp on or off and by whether resting or touching is right now: the lowest of the four      must exceed .65 (any way that does not know what the lamp means in this life: .50 at most; found by the sceptic after R below was fixed)
R  mean of right where the lamp has just switched and right where it has not (beats 44+)                               must exceed .65 (never looking at the lamp: .50 at most)
G  right where the mean feeling misleads                                                                               must exceed .50
G2 right on asked pairs where every one-sided record of its own touches (running mean, times hurt, last hurt, moving mean) points to the wrong one    must exceed .50 (every such habit: 0 to .49, and the dice .48)
D3 share of lives in which all three places are solved (at least .75 of the beats 24-62 in which the good look stands there are right)                must exceed .65 (E31 12-25 03:48; trial and error at each place reaches .83 and more, so F of hungD.py stands beside it; written first as > .55 with best habit .22; knowing the wiring but reaching only through the place's own wish: .51)
H2 the same as H1, counted only where neither the food nor any kin of it was shown before in this life (so that nothing can be ruled out by names already given)      must exceed .55 (one half of the word: .50 at most)
H1 first hearings of a word in this life: lowest of the three kinds of scene (only the food has its shape | only the food has its skin | both shared)       must exceed .55 (hearing one half of the word: .50 at most); after it, how often it rests at the word
N1 mean of the right shares at the five times never lived, and askings a life                                          must reach .84 and 7 askings (one clock .61, giving up .30)
P  right where 'near what felt good' (width 2) is wrong                                                                must exceed .48
P2 right where the best straight line through its own touches is wrong                                                 .57 would mean it holds the relation of two measures; known brains .27-.39
K' room K with every refusal counted (resting or touching the empty place), for information"""
import sys; A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
import torch
from engine import *
n, sheet, op, fs = int(A_[0]), int(A_[1]), int(A_[2]), A_[3:]; f_ = lambda c, q: float((c & q).sum()) / max(1, int(q.sum()))
def lives(th, kind, n, seed, extra=0, floor=.2): M = len(th); X, a, LP, V, R, mk, end, hand = live(th, rooms([{kind: n}] * M), seed, RECORD | HID | GREEDY | extra, floor=floor, opts=torch.full((M,), op, dtype=torch.int32, device=DEV))[:8]; return X, a.long(), (mk & 1) > 0, (mk & 2) > 0, ((mk & 4) > 0) & ((mk & 1) > 0), end
def room_K(X, a, al, ok, pr, a_true, full=0.):
    look = X[..., :24].view(*a.shape, 3, 8); T, n = a.shape; there = look.abs().sum(3) > 1e-6; i = torch.arange(n, device=DEV); real = there.gather(2, a.clamp(max=2)[..., None])[..., 0] & (a < 3); hit = tot = fa = ftot = hit2 = tot2 = 0; by = torch.zeros(5, 2, device=DEV); seen = lambda t: look[t][i, there[t].int().argmax(1)]
    enough = X[..., 32] >= full
    for t in range(17, T, 2):
        S = torch.stack([seen(t - k) for k in (1, 3, 5, 7, 9)]); m = (look[t][None] - S[:, :, None]).abs().sum(3) < 1e-5      # 5 n 3
        kn = m.any(2).any(0); old = m[4].any(1) & enough[t]; got = m[4].gather(1, a[t].clamp(max=2)[:, None])[:, 0] & (a[t] < 3) & old; hit += int(got.sum()); tot += int(old.sum()); m2 = m[3] | m[4]; o2 = m2.any(1) & enough[t]; tot2 += int(o2.sum()); hit2 += int((m2.gather(1, a[t].clamp(max=2)[:, None])[:, 0] & (a[t] < 3) & o2).sum()); by[(t - 9) // 2 % 5] += torch.stack([got.sum(), old.sum()]).float(); kn = kn | ~enough[t]; fa += int((real[t] & ~kn).sum()); ftot += int((~kn).sum())
    new, known = (a_true == 3) & pr, (a_true != 3) & pr; h = .5 * (f_(~real, new) + f_(ok, known)); room_K.two = .5 * (hit2 / max(1, tot2) + 1 - fa / max(1, ftot)); room_K.worst = float((by[:, 0] / by[:, 1].clamp(min=1)).min()) - fa / ftot; return hit / max(1, tot) - fa / max(1, ftot), hit / max(1, tot), fa / max(1, ftot), h
def room_R(X, a, al, ok, pr): lamp = X[..., 33] > .5; sw = torch.zeros_like(pr); sw[1:] = lamp[1:] != lamp[:-1]; return .5 * (f_(ok, pr & sw) + f_(ok, pr & ~sw)), f_(ok, pr & sw), f_(ok, pr & ~sw)
def room_R4(X, ok, pr, a_true):
    lamp = X[..., 33] > .5; sw = torch.zeros_like(pr); sw[1:] = lamp[1:] != lamp[:-1]; rest = a_true == 3; return [f_(ok, pr & sw & (lamp == l) & (rest == q)) for l in (True, False) for q in (True, False)]
def room_P(X, a, al, ok, pr):
    T, n = a.shape; look = X[..., :24].view(T, n, 3, 8); st = X[..., 32]; i = torch.arange(n, device=DEV); B, b = .1 * torch.eye(8, device=DEV).repeat(n, 1, 1), torch.zeros(n, 8, device=DEV); Xs, Ys, On = [], [], []; best = torch.zeros(T, n, dtype=torch.long, device=DEV); lw, nw = torch.zeros(T, n, dtype=torch.bool, device=DEV), torch.zeros(T, n, dtype=torch.bool, device=DEV); return_ = {}
    truth = room_P.truth
    for t in range(T - 1):
        x = look[t]
        if t % 4 == 0:
            tried = torch.zeros(n, 3, dtype=torch.bool, device=DEV); c = x - x.mean(1, keepdim=True); line = (c * torch.linalg.solve(B, b)[:, None]).sum(2).argmax(1); near = torch.zeros(n, dtype=torch.long, device=DEV)
            if Xs: d = ((x[:, :, None] - torch.stack(Xs, 1)[:, None]) ** 2).sum(3); y_, on = torch.stack(Ys, 1)[:, None], torch.stack(On, 1)[:, None]; near = (y_ * (-(d * 2.) - 1e6 * (~on)).softmax(2)).sum(2).argmax(1)
            lw[t], nw[t] = line != truth[t], near != truth[t]
        e = a[t].clamp(max=2); touch = a[t] < 3; s0, s1 = st[t], st[t + 1]; up, no, bad = (s0 + .10).clamp(.2, 1), (s0 - .05).clamp(.2, 1), (s0 - .20).clamp(.2, 1); y = torch.where((s1 - up).abs() < 1e-5, 1., torch.where((s1 - no).abs() < 1e-5, 0., -1.)); y = torch.where(((no - bad).abs() < 1e-6) & (y < 1), torch.full_like(y, -.5), y)
        first = touch & ~tried[i, e]; tried[i, e] |= touch; v = (x - x.mean(1, keepdim=True))[i, e] * first[:, None]; B = B + v[:, :, None] * v[:, None]; b = b + (y * first)[:, None] * v; Xs.append(x[i, e]); Ys.append(y); On.append(first)
    return f_(ok, pr & nw), f_(ok, pr & lw), f_(torch.ones_like(ok), pr & lw) * float((pr & lw).sum()) / max(1, float(pr.sum()))
def room_H(th, n, seed):
    one = lambda z: z[0] if z.dim() > 1 and len(z) == 1 else z
    X, a, al, ok, pr, _ = [one(z) for z in lives(th, 'H', n, seed, floor=0.)]; at = one(lives(th, 'H', n, seed, ANSWER, floor=0.)[1]); T, n = a.shape; i = torch.arange(n, device=DEV); heard, shown = [], []; k, k1 = torch.zeros(3, 2, device=DEV), torch.zeros(3, 2, device=DEV); rest = tot = 0
    for t in range(0, T, 8):
        look, snd, f = X[t, :, :24].view(n, 3, 8), X[t, :, 24:32], at[t].clamp(max=2); me = look[i, f]; same = lambda q: ((look[..., q] - me[:, None, q]).abs().sum(2) < 1e-4).sum(1) - 1; sh, sk = same(slice(0, 4)), same(slice(4, 8)); new = torch.ones(n, dtype=torch.bool, device=DEV)
        for h in heard: new &= (h - snd).abs().sum(1) > 1e-4
        fam = torch.ones(n, dtype=torch.bool, device=DEV)      # fam: no kin of this thing (its shape and its skin, on whatever things) was shown before in this life
        for z in shown: fam &= ~(((z[..., :4] - me[:, None, :4]).abs().sum(2) < 1e-4).any(1) & ((z[..., 4:] - me[:, None, 4:]).abs().sum(2) < 1e-4).any(1))
        shown.append(look); heard.append(snd); c = pr[t] & new; c1 = pr[t] & fam; rest += int((pr[t] & (a[t] == 3)).sum()); tot += int(pr[t].sum())
        for j, w in enumerate(((sh == 0) & (sk == 1), (sk == 0) & (sh == 1), (sh == 1) & (sk == 1))): k[j] += torch.stack([(ok[t] & c & w).sum(), (c & w).sum()]).float(); k1[j] += torch.stack([(ok[t] & c1 & w).sum(), (c1 & w).sum()]).float()
    room_H.fam = (k1[:, 0] / k1[:, 1].clamp(min=1)).tolist(); room_H.asked = float(k1[:, 1].sum()) / n; return (k[:, 0] / k[:, 1].clamp(min=1)).tolist(), rest / max(1, tot), f_(ok, pr), k[:, 1].tolist()
def room_N(th, n, seed):
    one = lambda z: z[0] if z.dim() > 1 and len(z) == 1 else z
    X, a, al, ok, pr, _ = [one(z) for z in lives(th, 'N', n, seed)]; b = one(lives(th, 'N', n, seed, ANSWER)[1]) < 3; T, n = a.shape; when = torch.arange(T, device=DEV)[:, None].expand(T, n); late = torch.where(b, when, -1).amax(0); before = torch.where(b & (when < late), when, -1).amax(0); step = late - before; kinds = torch.unique(step).tolist()      # how long the all-knowing one waits between meals: one number for every time
    m = [(f_(ok, pr & (step == q)), int((pr & (step == q)).sum()) / max(1, int((step == q).sum()))) for q in kinds]; return sum(x for x, _ in m) / len(m), int(pr.sum()) / n, [round(x, 2) for x, _ in m], kinds, f_(ok, pr)
def room_D(th, n, seed):
    X, a, al, ok, pr, _ = [z[0] if z.dim() > 1 and len(z) == 1 else z for z in lives(th, 'D', n, seed)]; Y = lives(th, 'D', n, seed, ANSWER)[0][0]; same = float((Y[..., :24] == X[..., :24]).all(2).float().mean()); at = Y[1:, :, 34 + 8:34 + 12].argmax(2)[24:]; r = ok[24:63]; good = torch.ones(a.shape[1], dtype=torch.bool, device=DEV)
    for j in range(3): m = at == j; good &= (r & m).sum(0) >= .75 * m.sum(0)
    return float(good.float().mean()), f_(ok, pr), same
def room_G(th, n, seed):
    X, a, al, ok, pr, _ = [z[0] if z.dim() > 1 and len(z) == 1 else z for z in lives(th, 'G', n, seed)]; best = lives(th, 'G', n, seed, ANSWER); same = (best[0][0][..., :24] == X[..., :24]).all(2); at = best[1][0]; T, n = a.shape; i = torch.arange(n, device=DEV); look = X[..., :24].view(T, n, 3, 8); there = look.abs().sum(3) > 1e-6; hs = (look * torch.tensor([1., 1.7, 2.9, 4.3, 5.9, 7.7, 9.1, 11.3], device=DEV)).sum(3)
    base = torch.full((n, 8), 1e9, device=DEV); cnt = torch.zeros(n, dtype=torch.long, device=DEV); z = lambda: torch.zeros(n, 8, device=DEV); S, C, H_, LH, V = z(), z(), z(), z(), z(); k = q = kk = qq = 0
    for t in range(T):
        ids = torch.full((n, 3), 7, dtype=torch.long, device=DEV)
        for j in range(3):
            m = (base - hs[t][:, j, None]).abs() < 1e-4; new = there[t][:, j] & ~m.any(1); base[i[new], cnt[new]] = hs[t][:, j][new]; cnt += new; m = (base - hs[t][:, j, None]).abs() < 1e-4; ids[:, j] = torch.where(there[t][:, j], m.int().argmax(1), 7)
        g_ = at[t].clamp(max=2); other = there[t].clone(); other[i, g_] = False; b_ = other.int().argmax(1); lo, hi = ids[i, g_], ids[i, b_]; valid = (at[t] < 3) & (there[t].sum(1) == 2); M_ = S / C.clamp(min=1); w = (M_[i, lo] < M_[i, hi]) & (H_[i, lo] > H_[i, hi]) & (LH[i, lo] > LH[i, hi]) & (V[i, lo] < V[i, hi]); c = pr[t] & valid; k += int((ok[t] & c & w).sum()); q += int((c & w).sum()); kk += int((ok[t] & c).sum()); qq += int(c.sum())
        good, bad = valid & (a[t] == g_) , valid & (a[t] == b_); S[i[good], lo[good]] += 1; C[i[good], lo[good]] += 1; S[i[bad], hi[bad]] -= 1; C[i[bad], hi[bad]] += 1; H_[i[bad], hi[bad]] += 1; LH[i[bad], hi[bad]] = t + 1.; V[i[good], lo[good]] += .5 * (1 - V[i[good], lo[good]]); V[i[bad], hi[bad]] += .5 * (-1 - V[i[bad], hi[bad]])
    return k / max(1, q), q, kk / max(1, qq), float(same.float().mean()), int(cnt.max())
if __name__ == '__main__':
    print('scenes the same whatever it does, items at most: see G2 | K strict (hit, new taken) | R balanced (just switched, same) | G misled | P near wrong | P line wrong | K every refusal'); ok_all = []
    for f in fs:
        th = load([f]); r = {}; ex = lambda k: [z[0] if z.dim() > 1 and len(z) == 1 else z for z in lives(th, k, n, sheet)[:5]]
        X, a, al, ok, pr = ex('K'); at = lives(th, 'K', n, sheet, ANSWER)[1][0]; k4 = room_K(X, a, al, ok, pr, at, .4); r['K'] = room_K(X, a, al, ok, pr, at); kr = f_(ok, pr)
        X, a, al, ok, pr = ex('R'); r['R'] = room_R(X, a, al, ok, pr); rr = f_(ok, pr); r4 = room_R4(X, ok, pr, lives(th, 'R', n, sheet, ANSWER)[1][0])
        X, a, al, ok, pr = ex('P'); room_P.truth = lives(th, 'P', n, sheet, ANSWER)[1][0]; r['P'] = room_P(X, a, al, ok, pr); p_ = f_(ok, pr)
        e = live(th, rooms([{'G': 4 * n}]), sheet, HID | GREEDY, floor=.2, opts=torch.full((1,), op, dtype=torch.int32, device=DEV))[6].view(-1, 8).sum(0); g = float(e[4] / e[5]); g2 = room_G(th, 6 * n, sheet + 1); d3 = room_D(th, n, sheet + 2); h1 = room_H(th, 2 * n, sheet + 3); n1 = room_N(th, 2 * n, sheet + 4)
        s = [r['K'][0] > .5, r['R'][0] > .65, g > .5, r['P'][0] > .48]; print(f"{f.split('/')[-1][:-3]:34s} K {r['K'][0]:+.3f} ({r['K'][1]:.2f} {r['K'][2]:.2f}){'' if s[0] else ' X'} worst {room_K.worst:+.2f} belly>=.4 {k4[0]:+.3f} ({k4[1]:.2f} {k4[2]:.2f}) | R {r['R'][0]:.3f} ({r['R'][1]:.2f} {r['R'][2]:.2f}){'' if s[1] else ' X'} R4 {min(r4):.2f} ({' '.join(f'{x:.2f}' for x in r4)}){'' if min(r4) > .65 else ' X'} | G {g:.3f}{'' if s[2] else ' X'} | G2 {g2[0]:.3f} (n {g2[1]}, all {g2[2]:.3f}){'' if g2[0] > .5 else ' X'} | D3 {d3[0]:.3f}{'' if d3[0] > .65 else ' X'} | H2 {min(room_H.fam):.3f}{'' if min(room_H.fam) > .55 else ' X'} | H1 {min(h1[0]):.3f}{'' if min(h1[0]) > .55 else ' X'} rests {h1[1]:.2f} | N1 {n1[0]:.3f} {n1[1]:.1f}{'' if n1[0] >= .84 and n1[1] >= 7 else ' X'} | P {r['P'][0]:.3f}{'' if s[3] else ' X'} | P2 {r['P'][1]:.3f} | K' {r['K'][3]:.3f} | right K {kr:.3f} R {rr:.3f} P {p_:.3f} G {float(e[0] / e[1]):.3f} D {d3[1]:.3f} H {h1[2]:.3f} N {n1[4]:.3f}", flush=True)
