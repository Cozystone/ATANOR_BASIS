# gift 32768, third form (12-25 06:50): three gates, for the core, for what the sheets keep and for what is written on them; nothing is paid back; a look never counts for less than its seconds
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
s = Path('fast4/life.cu').read_text(encoding='utf-8'); i = s.index('EVENT: with TIME, time can be counted ahead'); j = s.index('\n', i)
s = s[:i] + "EVENT: with TIME, a look may count for more than its seconds, up to a whole step: time counted = s + max(1 - s, 0) x gate.  Three learned gates, for the core, for what the sheets keep, for how firmly is written, all hearing the scene and the core (3 x 228 wires, at birth nearly shut: by the second).  What goes on is lived by the second, what is new can be taken in whole however short the look" + s[j:]
i = s.index('F_ float ahead('); j = s.index('\n', i); s = s[:i] + s[j + 1:]; Path('fast4/life.cu').write_text(s, encoding='utf-8', newline='\n')
patch('life.cu', [
 (", owe0 = 0.f, owe1 = 0.f;", ";"), ("if (flags & WIPE) { owe0 = owe1 = 0.f; ", "if (flags & WIPE) { "),
 ("float ec = op & TIME ? el : 1.f, es = ec; if ((op & EVENT) && (op & TIME)) { const float *bw = w + at[34], *bb = w + at[35]; float s0 = bb[0], s1 = bb[1]; for (int i = 0; i < NX; i++) { s0 += bw[2 * i] * x[i]; s1 += bw[2 * i + 1] * x[i]; } for (int i = 0; i < H; i++) { s0 += bw[2 * (NX + i)] * h[i]; s1 += bw[2 * (NX + i) + 1] * h[i]; } ec = ahead(el, sig(s0), owe0); es = ahead(el, sig(s1), owe1); }",
  "float ec = op & TIME ? el : 1.f, es = ec, ew = ec; if ((op & EVENT) && (op & TIME) && el < 1.f) { const float *bw = w + at[34], *bb = w + at[35]; float s0 = bb[0], s1 = bb[1], s2 = bb[2]; for (int i = 0; i < NX; i++) { s0 += bw[3 * i] * x[i]; s1 += bw[3 * i + 1] * x[i]; s2 += bw[3 * i + 2] * x[i]; } for (int i = 0; i < H; i++) { s0 += bw[3 * (NX + i)] * h[i]; s1 += bw[3 * (NX + i) + 1] * h[i]; s2 += bw[3 * (NX + i) + 2] * h[i]; } ec = el + (1.f - el) * sig(s0); es = el + (1.f - el) * sig(s1); ew = el + (1.f - el) * sig(s2); }"),
 ("float ew = op & TRACE ? 1.f : es, s1g = sig(g0);", "if (op & TRACE) ew = 1.f; float s1g = sig(g0);"),
])
s = Path('fast4/learn.cu').read_text(encoding='utf-8')
def cut(a, z, new):
    global s; i = s.index(a); j = s.index(z, i); s = s[:i] + new + s[j:]
cut('#define HX (3 * H + 2)', '// ---- wishes, worth, foresight', r'''#define HX (3 * H + 3)      // the core's inputs and three more: the gates by which a look counts for more than its seconds (gift 32768)
#define HD (4 * H + 3)
#define EVENT 32768
// EC  M T b 7: the time counted by the core, by what is kept, by what is written | the three gates | how much there is to add
extern "C" __global__ void cell_fwd(int M, int b, int T, int t, const float* XW, const float* hw, float* HS, float* SV, const float* EL, float* EC, const int* opts) {
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life, rh = ((size_t)m * (T + 1) + t) * b + life; const float *x = XW + rt * HX + i, *q = hw + (size_t)row * HX + i; float *sv = SV + rt * 4 * H + i, el = EL[rt], c_[3] = {el, el, el}, s_[3] = {0, 0, 0}, more = opts[m] & EVENT ? fmaxf(1.f - el, 0.f) : 0.f;
  if (more > 0) for (int k = 0; k < 3; k++) { s_[k] = sig(XW[rt * HX + 3 * H + k] + hw[(size_t)row * HX + 3 * H + k]); c_[k] = el + more * s_[k]; }
  if (i == 0) { float* o = EC + rt * 7; for (int k = 0; k < 3; k++) { o[k] = c_[k]; o[3 + k] = s_[k]; } o[6] = more; }
  float s = q[2 * H], r = sig(x[0] + q[0]), a = x[H] + q[H], z = kept(a, c_[0]), c = tanhf(x[2 * H] + r * s), o = HS[rh * H + i]; sv[0] = r; sv[H] = lsig(a); sv[2 * H] = c; sv[3 * H] = s; HS[(rh + b) * H + i] = c + z * (o - c);
}
extern "C" __global__ void cell_bwd(int M, int b, int T, int t, const float* HS, const float* SV, const float* DY, const float* cr, float* gz, float* DD, const float* EC, const int* opts) {      // cr: what comes back from the beat after; gz: the part that goes straight on.  DD  M T b HD: c r z s, then the three gates (the last two are filled in before)
  __shared__ float acc[H];
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life; const float* sv = SV + rt * 4 * H + i; float ec = EC[rt * 7], r = sv[0], lz = sv[H], z = expf(ec * lz), c = sv[2 * H], s = sv[3 * H], h0 = HS[(((size_t)m * (T + 1) + t) * b + life) * H + i], g = cr[(size_t)row * H + i] + DY[rt * H + i], dc = g * -expm1f(ec * lz) * (1 - c * c); float *o = DD + rt * HD + i;
  o[0] = dc; o[H] = dc * s * r * (1 - r); o[2 * H] = g * (h0 - c) * z * ec * -expm1f(lz); o[3 * H] = dc * r; gz[(size_t)row * H + i] = g * z;
  if (opts[m] & EVENT) { acc[i] = g * (h0 - c) * z * lz; __syncthreads(); if (i == 0) { float gc = 0; for (int k = 0; k < H; k++) gc += acc[k]; const float* e = EC + rt * 7; o[4 * H] = gc * e[3] * (1 - e[3]) * e[6]; } } else if (i == 0) o[4 * H] = 0.f;
}
''')
Path('fast4/learn.cu').write_text(s, encoding='utf-8', newline='\n'); print('learn.cu patched')
patch('engine.py', [
 ("('beat.weight', (2, NX + H)), ('beat.bias', (2,))]", "('beat.weight', (3, NX + H)), ('beat.bias', (3,))]"),
 ("th[:, c:d] = -2.      # at birth a look counts for its seconds and an eighth of what is missing to a whole step", "th[:, c:d] = torch.tensor([-2., -3., -2.], device=DEV)      # at birth a look counts for its seconds and little more"),
 ("EC, EL0 = e(M, T, b, 8), EL;", "EC = e(M, T, b, 7);"),
 ("f_.pad(p['cell.bias_hh_l0'], (0, 2))[:, None], e(M, b, H3 + 2)", "f_.pad(p['cell.bias_hh_l0'], (0, 3))[:, None], e(M, b, H3 + 3)"),
 ("EW = torch.where(tw, EL * EW.sign(), EW).contiguous()", "EW = torch.where(tw, EC[..., 2] * EW.sign(), EW).contiguous()"),
 ("XW.view(M, T, b, H3 + 2)", "XW.view(M, T, b, H3 + 3)"),
 ("DD, GB = e(M, T, b, 4 * H + 2), torch.zeros(M, b, device=DEV); DD[..., 4 * H + 1] = 0.;", "DD = e(M, T, b, 4 * H + 3); DD[..., 4 * H + 1:] = 0.;"),
 ("LEARN.debt_bwd(M * b, M, b, T, (dE[..., 0] + dE[..., 1] * tw[..., 0]).contiguous(), EL0, EC, DD, block=128) if evs else DD[..., 4 * H + 1].zero_();", "s_ = EC[..., 4:6]; DD[..., 4 * H + 1:] = torch.stack([dE[..., 0], dE[..., 1] * tw[..., 0]], 2).view(M, T, b, 2) * s_ * (1 - s_) * EC[..., 6:] if evs else 0.;"),
 ("cr, gs, DD, EL0, EC, GB, opts, block=H)", "cr, gs, DD, EC, opts, block=H)", 2),
 ("DD = DD.view(M, N, 4 * H + 2);", "DD = DD.view(M, N, 4 * H + 3);"),
])
patch('plain_5.py', [
 ("s_ = lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid(); e_, was_ = el[..., None], last[..., -2:]; rest_, due_ = (was_ - e_).relu(), (e_ - was_).relu(); more_ = s_ * (1 - due_ - rest_).relu(); owe_ = rest_ + more_; ec, es = (due_ + more_).unbind(2)      # gift 32768: time counted ahead, for the core and for the sheets, and paid back by the looks after",
  "ec, es, ew = (el[..., None] + (1 - el[..., None]).relu() * lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid()).unbind(2)      # gift 32768: how much of a whole step this look counts for: for the core, for what the sheets keep, for what is written"),
 ("ec = es = el\n    M, n = look.shape[:2]; h, SS_, last, led = st; owe_ = last[..., -2:];", "ec = es = ew = el\n    M, n = look.shape[:2]; h, SS_, last, led = st;"),
 ("lawful(g1_, (k_ * k_).sum(2).clamp(min=1e-8), es);", "lawful(g1_, (k_ * k_).sum(2).clamp(min=1e-8), ew);"),
 ("g = 1 - (1 - g) ** es if timed", "g = 1 - (1 - g) ** ew if timed"),
 ("felt.to(look.dtype), owe_], 2), led)", "felt.to(look.dtype)], 2), led)"), ("z(K * D + 1 + W + 17 + 2),", "z(K * D + 1 + W + 17),"),
 ("('beat.weight', (2, 51 + H)), ('beat.bias', (2,))", "('beat.weight', (3, 51 + H)), ('beat.bias', (3,))"),
])
