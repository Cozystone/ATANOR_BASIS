# gift 32768 rebuilt (12-25 06:36): time can be counted ahead, but it is paid back.  A look may count for a whole step (a learned gate), the looks after it count for less until the clock has caught up, so a day stays a day.
# gift 65536 LAW: the same second looked at once or four times leaves the same trace (the exact law of time for what is written).
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('life.cu', [
 ("EVENT = 32768 };      // EVENT: with TIME, the infant learns how much of a whole step a look counts for: time counted = s + (1 - s) x gate, s the seconds since the last look, one gate for the core and one for the sheets, both hearing the scene and the core (2 x 228 wires, at birth nearly shut: by the second).",
  "EVENT = 32768, LAW = 65536 };      // LAW: with TIME, a second leaves the same trace on the sheets however often it is looked at (the part of the error mended is 1 - (1 - part)^seconds).  EVENT: with TIME, time can be counted ahead, up to a whole step a look, and is paid back by the looks after it, so that a day stays a day; how much is counted ahead is a learned gate, one for the core and one for the sheets, both hearing the scene and the core (2 x 228 wires, at birth nearly shut: by the second)."),
 ("F_ float kept(float x, float dt) { return expf(-dt * log1pf(expf(-x))); }", "F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }\nF_ float kept(float x, float dt) { return expf(dt * lsig(x)); }"),
 ("\nextern \"C\" __global__ void life(", "F_ float ahead(float dt, float s, float& owe) { float rest = fmaxf(owe - dt, 0.f), due = fmaxf(dt - owe, 0.f), more = s * fmaxf(1.f - due - rest, 0.f); owe = rest + more; return due + more; }      // time counted at a look: what is due, and what is counted ahead (never more than a whole step, never more than a step owed)\nF_ float lawful(float sg, float kk, float dt) { if (dt == 1.f) return 2.f * sg; kk = fmaxf(kk, 1e-8f); float a = 2.f * sg * kk, lu = a < .95f ? log1pf(-a) : -2.995732273553991f, over = fmaxf(a - .95f, 0.f); return (-expm1f(dt * lu) + over * dt * expf((dt - 1.f) * lu)) / kk; }\n\nextern \"C\" __global__ void life("),
 ("float el = 1.f, lived = 0.f;", "float el = 1.f, lived = 0.f, owe0 = 0.f, owe1 = 0.f;"),
 (" bool timed = (op & TIME) && el != 1.f, timedw = timed && !(op & TRACE);", ""),
 ("if (flags & WIPE) { for (int i = 0; i < H; i++) h[i] = 0;", "if (flags & WIPE) { owe0 = owe1 = 0.f; for (int i = 0; i < H; i++) h[i] = 0;"),
 ("float ec = el, es = el; if ((op & EVENT) && timed) {", "float ec = op & TIME ? el : 1.f, es = ec; if ((op & EVENT) && (op & TIME)) {"),
 ("ec = el + (1.f - el) * sig(s0); es = el + (1.f - el) * sig(s1); }", "ec = ahead(el, sig(s0), owe0); es = ahead(el, sig(s1), owe1); }"),
 ("z = timed ? kept(xw[H + i] + hw[H + i], ec)", "z = ec != 1.f ? kept(xw[H + i] + hw[H + i], ec)"),
 ("g0 = timedw ? 2.f * (1.f - kept(-g0, es)) : 2.f * sig(g0); float firm = .5f * g0; if (op & ONCE)", "float ew = op & TRACE ? 1.f : es, s1g = sig(g0); g0 = ew != 1.f ? 2.f * (1.f - kept(-g0, ew)) : 2.f * s1g; float firm = .5f * g0; bool law = (op & LAW) && !(op & ONCE) && ew != 1.f; if (law) { float kk = 0; for (int i = 0; i < P; i++) kk += pre[i] * pre[i]; g0 = lawful(s1g, kk, ew); } if (op & ONCE)"),
 ("g1 = timed ? kept(g1, es) : sig(g1);", "g1 = es != 1.f ? kept(g1, es) : sig(g1);"),
 ("if (op & ONCE) { float kk = .02f; for (int i = 0; i < P; i++) kk += p2[i] * p2[i]; g0 = firm / kk; }", "if (law) { float kk = 0; for (int i = 0; i < P; i++) kk += p2[i] * p2[i]; g0 = lawful(s1g, kk, ew); } if (op & ONCE) { float kk = .02f; for (int i = 0; i < P; i++) kk += p2[i] * p2[i]; g0 = firm / kk; }"),
])
s = Path('fast4/learn.cu').read_text(encoding='utf-8')
def cut(a, z, new):      # from the line that starts with a up to (not with) the line that starts with z
    global s; i = s.index(a); j = s.index(z, i); s = s[:i] + new + s[j:]
s = s.replace("F_ float kept(float x, float dt) { return dt == 1.f ? sig(x) : expf(-dt * log1pf(expf(-x))); }", "F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }\nF_ float kept(float x, float dt) { return dt == 1.f ? sig(x) : expf(dt * lsig(x)); }"); assert 'F_ float lsig' in s
cut('extern "C" __global__ void sheet_fwd(', '// ---- how much better than foreseen', r'''#define ONCE_ 16384
#define LAW_ 65536
extern "C" __global__ void sheet_fwd(int M, int b, int T, const float* J, const float* KY, float* q, float* SS, float* E, const float* EL, const float* EW, const int* opts) {      // EL: time counted for the fading, EW: for the writing;  gift 16384: a write is divided by the size of the stamp;  gift 65536: a second leaves the same trace however often it is looked at
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; float S[Q * P]; bool once = opts[m] & ONCE_, law_ = (opts[m] & LAW_) && !once;
  for (int i = 0; i < Q * P; i++) S[i] = 0.f;
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life; const float *j = J + row * 38, *ky = KY + row * TK * P; float pre[P], kk = 0.f; float *ss = SS + ((size_t)id * T + t) * Q * P, *o = q + row * TK * Q, *en = E + row * Q;
    for (int i = 0; i < P; i++) { pre[i] = tanhf(j[i]) * .2041241452319315f; kk += pre[i] * pre[i]; } float ew = fabsf(EW[row]), g = ew == 1.f ? 2.f * sig(j[24]) : 2.f * (1.f - kept(-j[24], ew)), k = kept(j[25], EL[row]); if (once) g *= .5f / (kk + .02f); if (law_ && ew != 1.f) { float k_ = fmaxf(kk, 1e-8f), a = 2.f * sig(j[24]) * k_, lu = a < .95f ? log1pf(-a) : -2.995732273553991f; g = (-expm1f(ew * lu) + fmaxf(a - .95f, 0.f) * ew * expf((ew - 1.f) * lu)) / k_; }
    for (int r = 0; r < Q; r++) { float e = tanhf(j[26 + r]); for (int i = 0; i < P; i++) { ss[r * P + i] = S[r * P + i]; e -= S[r * P + i] * pre[i]; } e *= g; en[r] = e; for (int i = 0; i < P; i++) S[r * P + i] = S[r * P + i] * k + e * pre[i]; }
    for (int c = 0; c < TK; c++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * ky[c * P + i]; o[c * Q + r] = s; }
  }
}
// dq in, dJ and dKY out
extern "C" __global__ void sheet_bwd(int M, int b, int T, const float* J, const float* KY, const float* SS, const float* E, const float* dq, float* dJ, float* dKY, const float* EL, const float* EW, float* dE, const int* opts) {      // dE  M T b 2: what the time counted for keeping and for writing should have been moved by
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; float B[Q * P]; bool once = opts[m] & ONCE_, law_ = (opts[m] & LAW_) && !once;      // B: what the sheet after this beat should have been moved by
  for (int i = 0; i < Q * P; i++) B[i] = 0.f;
  for (int t = T - 1; t >= 0; t--) {
    size_t row = ((size_t)m * T + t) * b + life; const float *j = J + row * 38, *ky = KY + row * TK * P, *ss = SS + ((size_t)id * T + t) * Q * P, *en = E + row * Q, *d = dq + row * TK * Q; float *oj = dJ + row * 38, *ok = dKY + row * TK * P; float pre[P], dpre[P], kk = 0.f; for (int i = 0; i < P; i++) { pre[i] = tanhf(j[i]) * .2041241452319315f; dpre[i] = 0.f; kk += pre[i] * pre[i]; }
    float ew = fabsf(EW[row]), el = EL[row], sg = sig(j[24]), k = kept(j[25], el), dk = 0.f, dg = 0.f, g, gj, gk = 0.f, ge, soft = -lsig(-j[24]);      // g and how it follows the gate (gj), the size of the stamp (gk) and the time counted (ge);  dg: what g should have been moved by
    if (law_ && ew != 1.f) { float k_ = fmaxf(kk, 1e-8f), a = 2.f * sg * k_, lu = a < .95f ? log1pf(-a) : -2.995732273553991f, ov = fmaxf(a - .95f, 0.f), sl = ew * expf((ew - 1.f) * lu); g = (-expm1f(ew * lu) + ov * sl) / k_; gj = sl * 2.f * sg * (1.f - sg); gk = (sl * 2.f * sg - g) / k_; ge = (-expf(ew * lu) * lu + ov * expf((ew - 1.f) * lu) * (1.f + ew * lu)) / k_; }
    else { float qe = ew == 1.f ? sig(-j[24]) : kept(-j[24], ew), size = once ? .5f / (kk + .02f) : 1.f; g = ew == 1.f ? 2.f * sg * size : 2.f * (1.f - qe) * size; gj = 2.f * ew * qe * sg * size; ge = 2.f * qe * soft * size; if (once) gk = -g / (kk + .02f); }
    for (int c = 0; c < TK; c++) for (int i = 0; i < P; i++) { float s = 0; for (int r = 0; r < Q; r++) s += (ss[r * P + i] * k + en[r] * pre[i]) * d[c * Q + r]; ok[c * P + i] = s; }
    for (int r = 0; r < Q; r++) {
      for (int c = 0; c < TK; c++) { float v = d[c * Q + r]; for (int i = 0; i < P; i++) B[r * P + i] += v * ky[c * P + i]; }
      float po = tanhf(j[26 + r]), raw = po, dw = 0.f; for (int i = 0; i < P; i++) { raw -= ss[r * P + i] * pre[i]; dw += B[r * P + i] * pre[i]; dpre[i] += B[r * P + i] * en[r]; dk += B[r * P + i] * ss[r * P + i]; }
      dg += dw * raw; oj[26 + r] = g * dw * (1 - po * po); for (int i = 0; i < P; i++) { dpre[i] -= g * ss[r * P + i] * dw; B[r * P + i] = B[r * P + i] * k - g * dw * pre[i]; }
    }
    for (int i = 0; i < P; i++) { float q = pre[i] * 4.898979485566356f; oj[i] = (dpre[i] + 2.f * pre[i] * gk * dg) * .2041241452319315f * (1 - q * q); } oj[24] = dg * gj; oj[25] = dk * k * el * sig(-j[25]); dE[row * 2] = dk * k * lsig(j[25]); dE[row * 2 + 1] = dg * ge;
  }
}

''')
cut('// ---- the core one beat at a time', '// ---- wishes, worth, foresight', r'''// ---- the core one beat at a time, the big products left to the card's own library (12-25 00:05). A block = one life, a thread = one cell
#define HX (3 * H + 2)      // the core's inputs and two more: the gates by which time is counted ahead (gift 32768)
#define HD (4 * H + 2)
#define EVENT 32768
// EC  M T b 8: the time counted by the core and by the sheets | room left to count ahead | owed after the look | the two gates
extern "C" __global__ void cell_fwd(int M, int b, int T, int t, const float* XW, const float* hw, float* HS, float* SV, const float* EL, float* EC, const int* opts) {
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life, rh = ((size_t)m * (T + 1) + t) * b + life; const float *x = XW + rt * HX + i, *q = hw + (size_t)row * HX + i; float *sv = SV + rt * 4 * H + i, el = EL[rt], c_[2] = {el, el}, s_[2] = {0, 0}, ro[2] = {0, 0}, ow[2] = {0, 0};
  if (opts[m] & EVENT) for (int k = 0; k < 2; k++) { float s = sig(XW[rt * HX + 3 * H + k] + hw[(size_t)row * HX + 3 * H + k]), owe = t ? EC[(rt - b) * 8 + 4 + k] : 0.f, rest = fmaxf(owe - el, 0.f), due = fmaxf(el - owe, 0.f); ro[k] = fmaxf(1.f - due - rest, 0.f); s_[k] = s; c_[k] = due + s * ro[k]; ow[k] = rest + s * ro[k]; }
  if (i == 0) { float* o = EC + rt * 8; for (int k = 0; k < 2; k++) { o[k] = c_[k]; o[2 + k] = ro[k]; o[4 + k] = ow[k]; o[6 + k] = s_[k]; } }
  float s = q[2 * H], r = sig(x[0] + q[0]), a = x[H] + q[H], z = kept(a, c_[0]), c = tanhf(x[2 * H] + r * s), o = HS[rh * H + i]; sv[0] = r; sv[H] = lsig(a); sv[2 * H] = c; sv[3 * H] = s; HS[(rh + b) * H + i] = c + z * (o - c);
}
extern "C" __global__ void cell_bwd(int M, int b, int T, int t, const float* HS, const float* SV, const float* DY, const float* cr, float* gz, float* DD, const float* EL, const float* EC, float* GB, const int* opts) {      // cr: what comes back from the beat after; gz: the part that goes straight on.  DD  M T b HD: c r z s, then the two gates (the second is filled in before);  GB  M b: what the core's debt after this look should have been moved by
  __shared__ float acc[H];
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life; const float* sv = SV + rt * 4 * H + i; float ec = EC[rt * 8], r = sv[0], lz = sv[H], z = expf(ec * lz), c = sv[2 * H], s = sv[3 * H], h0 = HS[(((size_t)m * (T + 1) + t) * b + life) * H + i], g = cr[(size_t)row * H + i] + DY[rt * H + i], dc = g * -expm1f(ec * lz) * (1 - c * c); float *o = DD + rt * HD + i;
  o[0] = dc; o[H] = dc * s * r * (1 - r); o[2 * H] = g * (h0 - c) * z * ec * -expm1f(lz); o[3 * H] = dc * r; gz[(size_t)row * H + i] = g * z;
  if (opts[m] & EVENT) { acc[i] = g * (h0 - c) * z * lz; __syncthreads(); if (i == 0) { float gc = 0; for (int k = 0; k < H; k++) gc += acc[k]; const float* e = EC + rt * 8; float back = GB[row], more = gc + back, used = e[2] > 0 ? more * e[6] : 0.f, owe = t ? EC[(rt - b) * 8 + 4] : 0.f; o[4 * H] = more * e[6] * (1 - e[6]) * e[2]; GB[row] = owe > EL[rt] ? back - used : used - gc; } } else if (i == 0) o[4 * H] = 0.f;
}
extern "C" __global__ void debt_bwd(int M, int b, int T, const float* G, const float* EL, const float* EC, float* DD) {      // the same for the sheets, whose time counted should have been moved by G  M T b
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; float back = 0;
  for (int t = T - 1; t >= 0; t--) { size_t rt = ((size_t)m * T + t) * b + life; const float* e = EC + rt * 8; float gc = G[rt], more = gc + back, used = e[3] > 0 ? more * e[7] : 0.f, owe = t ? EC[(rt - b) * 8 + 5] : 0.f; DD[rt * HD + 4 * H + 1] = more * e[7] * (1 - e[7]) * e[3]; back = owe > EL[rt] ? back - used : used - gc; }
}
''')
Path('fast4/learn.cu').write_text(s, encoding='utf-8', newline='\n'); print('learn.cu patched')
patch('engine.py', [
 ("BIND, ONCE, EVENT, XL, XU = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 24,", "BIND, ONCE, EVENT, LAW, XL, XU = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 24,"),
 ("EC = e(M, T, b, 4);", "EC, EL0 = e(M, T, b, 8), EL;"),
 ("J, KY, q, SS, E, EL, EW, block=128)", "J, KY, q, SS, E, EL, EW, opts, block=128)"),
 ("KY2, q2, SS2, EE2, EL, EW, block=128)", "KY2, q2, SS2, EE2, EL, EW, opts, block=128)"),
 ("dE2 := e(M, N, 2), block=128)", "dE2 := e(M, N, 2), opts, block=128)"),
 ("dq, dJ, dKY, EL, EW, dE, block=128);", "dq, dJ, dKY, EL, EW, dE, opts, block=128);"),
 ("DD[..., 4 * H + 1] = ((dE[..., 0] + dE[..., 1] * tw[..., 0]).view(M, T, b) * EC[..., 3]) if evs else 0.;", "LEARN.debt_bwd(M * b, M, b, T, (dE[..., 0] + dE[..., 1] * tw[..., 0]).contiguous(), EL0, EC, DD, block=128) if evs else DD[..., 4 * H + 1].zero_();"),
 ("DD = e(M, T, b, 4 * H + 2);", "DD, GB = e(M, T, b, 4 * H + 2), torch.zeros(M, b, device=DEV); DD[..., 4 * H + 1] = 0.;"),
 ("cr, gs, DD, EC, opts, block=H)", "cr, gs, DD, EL0, EC, GB, opts, block=H)", 2),
])
patch('plain_5.py', [
 ("s_ = lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid(); ec, es = el + (1 - el) * s_[..., 0], el + (1 - el) * s_[..., 1]      # gift 32768: how much of a whole step this look counts for, for the core and for the sheets",
  "s_ = lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid(); e_, was_ = el[..., None], last[..., -2:]; rest_, due_ = (was_ - e_).relu(), (e_ - was_).relu(); more_ = s_ * (1 - due_ - rest_).relu(); owe_ = rest_ + more_; ec, es = (due_ + more_).unbind(2)      # gift 32768: time counted ahead, for the core and for the sheets, and paid back by the looks after"),
 ("    timed = el is not None and bool(opts & 2048); ec = es = el\n    M, n = look.shape[:2]; h, SS_, last, led = st;", "    timed = el is not None and bool(opts & 2048); ec = es = el\n    M, n = look.shape[:2]; h, SS_, last, led = st; owe_ = last[..., -2:];"),
 ("firm = lambda k_: g / ((k_ * k_).sum(2) + .02) if opts & 16384 else 2 * g;", "firm = lambda k_: g / ((k_ * k_).sum(2) + .02) if opts & 16384 else 2 * g if not (timed and opts & 65536 and not opts & 4096) else lawful(g1_, (k_ * k_).sum(2).clamp(min=1e-8), es);"),
 ("keep = keep ** es if timed else keep; g = ", "keep = keep ** es if timed else keep; g1_ = g; g = "),
 ("la_, fe_ = last[..., K * D:K * D + 1 + W], last[..., K * D + 1 + W:];", "la_, fe_ = last[..., K * D:K * D + 1 + W], last[..., K * D + 1 + W:K * D + 1 + W + 17];"),
 ("torch.cat([look.flatten(2), lampl, sound, felt.to(look.dtype)], 2), led)", "torch.cat([look.flatten(2), lampl, sound, felt.to(look.dtype), owe_], 2), led)"),
 ("z(K * D + 1 + W + 17),", "z(K * D + 1 + W + 17 + 2),"),
 ("def beat(p, look,", "def lawful(g, kk, e): a = 2 * g * kk; u = (1 - a).clamp(min=.05); return (1 - u ** e + (a - .95).relu() * e * u.detach() ** (e - 1)) / kk      # gift 65536: a second leaves the same trace however often it is looked at\ndef beat(p, look,"),
])
patch('t26.py', [("[1291 + 2048, 1289 + 2048 + 32768, 1289 + 2048 + 4096 + 16384 + 32768, 1291 + 16384, 11 + 2048 + 32768, 1289 + 2048 + 8192 + 16384 + 32768, 1803 + 2048 + 8192]", "[1291 + 2048, 1289 + 2048 + 32768, 1289 + 2048 + 32768 + 65536, 1291 + 16384, 11 + 2048 + 32768 + 65536, 1289 + 2048 + 4096 + 16384 + 32768, 1803 + 2048 + 8192 + 65536]")])
