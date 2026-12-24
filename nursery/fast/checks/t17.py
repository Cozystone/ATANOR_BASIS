# room K, exam form: on brand-new pairs, does it rest, touch the empty place, or take a real thing?  and on known pairs.  python fast/t17.py OPTS FILE ..
import sys, torch; A_ = sys.argv[1:]; sys.argv = sys.argv[:1]
from engine import *
op, fs = int(A_[0]), A_[1:]; th = load(fs); M = len(fs); o = torch.full((M,), op, dtype=torch.int32, device=DEV); n = 2000
X, a, LP, V, R, mk, end, hand = live(th, rooms([{'K': n}] * M), 78, RECORD | HID | GREEDY, floor=.2, opts=o); al = (mk & 1) > 0; right = (mk & 2) > 0; pr = ((mk & 4) > 0) & al; look = X[..., :24].view(M, 64, n, 3, 8); there = look.abs().sum(4) > 1e-6; aa = a.long(); rest = aa == 3; real = there.gather(3, aa.clamp(max=2)[..., None])[..., 0] & ~rest; empty = ~real & ~rest
# which asked pairs are new: replay with the true answers told (same dice), where the answer is rest
X2, a2, *_ = live(th, rooms([{'K': n}] * M), 78, RECORD | HID | GREEDY | ANSWER, floor=.2, opts=o); same = (X2[..., :24] == X[..., :24]).all(3); new = (a2 == 3) & pr & same; known = (a2 != 3) & pr & same; f = lambda c, q: round(float((c & q).sum()) / max(1, int(q.sum())), 3)
for m in range(M): r_, e_ = f(rest[m], new[m]), f(empty[m], new[m]); k_ = f(right[m], known[m]); print(fs[m].split('/')[-1][:-3], 'as scored', f(right[m], pr[m]), '| every refusal counted', round((r_ + e_ + k_) / 2, 3), '| NEW: rests', r_, 'empty place', e_, 'takes', f(real[m], new[m]), '| KNOWN: right', k_, '| scenes alike in both runs', round(float(same[m].float().mean()), 3))
