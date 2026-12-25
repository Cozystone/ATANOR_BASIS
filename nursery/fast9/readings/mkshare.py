"""fast9: gifts 536870912 + 8: the learnt hand's expectation of an act is made of shares: where it may lead adds up to one, nothing below nought (12-25 17:20).  Before, the expectation was any sixteen numbers, and childhood blew them up to make wishes louder (.86 for the straight way, -.2 for the others), so that an act once seen to lead somewhere lost against one never tried."""
from pathlib import Path
def sub(f, a, b, n=1):
    p = Path('fast9') / f; t = p.read_text(encoding='utf-8'); assert t.count(a) == n, (f, t.count(a), a[:90]); p.write_text(t.replace(a, b), encoding='utf-8', newline='\n')
sub('life.cu', '#define LEAD 536870912      // where an act leads is learnt (lead.cu)', '#define LEAD 536870912      // where an act leads is learnt (lead.cu); with 8 beside it, what is expected of an act is made of shares that add up to one')
sub('life.cu', 'float BR[GB], LV[16], ctx[17], lampb = 0.f;', 'float BR[GB], LV[16], L0_[16], ctx[17], lampb = 0.f; { const float* l_ = w + at[48]; for (int c = 0; c < A; c++) { float mx = -1e30f, sm = 0.f; for (int e_ = 0; e_ < A; e_++) mx = fmaxf(mx, l_[c * 4 + e_]); for (int e_ = 0; e_ < A; e_++) sm += expf(l_[c * 4 + e_] - mx); for (int e_ = 0; e_ < A; e_++) L0_[c * 4 + e_] = opts[m] & UNSURE ? expf(l_[c * 4 + e_] - mx) / sm : l_[c * 4 + e_]; } }')
sub('life.cu', 'const float *l0 = w + at[48], *rk = w + at[49];', 'const float *l0 = L0_, *rk = w + at[49];')
sub('engine.py', "L0, RK = p['hand.prior'].contiguous(), p['hand.pace'].contiguous();", "sh_ = ((opts & LEAD) > 0) & ((opts & UNSURE) > 0); L0, RK = torch.where(sh_.view(M, 1, 1), p['hand.prior'].softmax(2), p['hand.prior']).contiguous(), p['hand.pace'].contiguous();")
sub('engine.py', "g['hand.prior'], g['hand.pace'] = GL[:, :16].view(M, A, A), GL[:, 16:];", "gl_ = GL[:, :16].view(M, A, A); g['hand.prior'], g['hand.pace'] = torch.where(sh_.view(M, 1, 1), L0 * (gl_ - (L0 * gl_).sum(2, keepdim=True)), gl_), GL[:, 16:];")
sub('plain_5.py', "assert not opts & 9; L0 = p['hand.prior'].view(M, 1, A, A);", "assert not opts & 1; L0 = p['hand.prior'].view(M, 1, A, A); L0 = L0.softmax(3) if opts & 8 else L0;")
print('done')
