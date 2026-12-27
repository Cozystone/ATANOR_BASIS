// Learning in one stroke (12-25 00:12): the loops over the 64 beats of flock.learn, forwards and backwards, inside the card. Checked against torch's own differentiation (engine.py check).
#define NX 51
#define H 176
#define Q 12
#define P 24
#define K 3
#ifndef TK
#define TK 3
#endif
#define LN 32
#define F_ __device__ __forceinline__
F_ float sig(float x) { return 1.f / (1.f + expf(-x)); }
F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }
F_ float kept(float x, float dt) { return dt == 1.f ? sig(x) : expf(dt * lsig(x)); }      // sig(x) to the power of the time gone by since the last look (births without gift 2048 are handed 1)
F_ float4 fma4(float4 a, float v, float4 s) { return make_float4(a.x * v + s.x, a.y * v + s.y, a.z * v + s.z, a.w * v + s.w); }
F_ float at4(const float4* a, int i) { const float4& q = a[i >> 2]; return (i & 3) == 0 ? q.x : (i & 3) == 1 ? q.y : (i & 3) == 2 ? q.z : q.w; }

// ---- the core. A block = 32 lives x 11 groups of 16 cells. Weights in strips [gate x 11 + group][column][16].
extern "C" __global__ void core_fwd(int M, int b, int T, const float* X, const float* wts, int stride, const int* at, float* HS, float* SV) {
  // X  M T b NX;  HS  M (T+1) b H, HS[0] = 0;  SV  M T b 4 H : r z c s
  __shared__ float h[H][LN]; int nb = (b + LN - 1) / LN, blk = blockIdx.x, m = blk / nb, ln = threadIdx.x % LN, gr = threadIdx.x / LN, life = (blk % nb) * LN + ln; bool on = life < b; const float* w = wts + (size_t)m * stride; const float4 *b1 = (const float4*)(w + at[1]), *b2 = (const float4*)(w + at[3]);
  for (int i = 0; i < 16; i++) { h[gr * 16 + i][ln] = 0.f; if (on) HS[((size_t)m * (T + 1) * b + life) * H + gr * 16 + i] = 0.f; } __syncthreads();
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life; const float* x = X + row * NX; float4 xa[12], ha[12];
#pragma unroll
    for (int g = 0; g < 3; g++)
#pragma unroll
      for (int q = 0; q < 4; q++) { xa[g * 4 + q] = b1[(g * 11 + gr) * 4 + q]; ha[g * 4 + q] = b2[(g * 11 + gr) * 4 + q]; }
    const float4 *p0 = (const float4*)(w + at[0]) + (size_t)gr * NX * 4, *p1 = (const float4*)(w + at[2]) + (size_t)gr * H * 4;
    for (int c = 0; c < NX; c++) { float v = on ? x[c] : 0.f;
#pragma unroll
      for (int g = 0; g < 3; g++)
#pragma unroll
        for (int q = 0; q < 4; q++) xa[g * 4 + q] = fma4(p0[(g * 11 * NX + c) * 4 + q], v, xa[g * 4 + q]); }
    for (int c = 0; c < H; c++) { float v = h[c][ln];
#pragma unroll
      for (int g = 0; g < 3; g++)
#pragma unroll
        for (int q = 0; q < 4; q++) ha[g * 4 + q] = fma4(p1[(g * 11 * H + c) * 4 + q], v, ha[g * 4 + q]); }
    float nw[16]; float *sv = SV + row * 4 * H, *hs = HS + (((size_t)m * (T + 1) + t + 1) * b + life) * H + gr * 16;
#pragma unroll
    for (int i = 0; i < 16; i++) { float s = at4(ha + 8, i), r = sig(at4(xa, i) + at4(ha, i)), z = sig(at4(xa + 4, i) + at4(ha + 4, i)), c = tanhf(at4(xa + 8, i) + r * s), o = h[gr * 16 + i][ln]; nw[i] = c + z * (o - c); int u = gr * 16 + i; if (on) { sv[u] = r; sv[H + u] = z; sv[2 * H + u] = c; sv[3 * H + u] = s; hs[i] = nw[i]; } }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; i++) h[gr * 16 + i][ln] = nw[i];
    __syncthreads();
  }
}
// DY  M T b H: what every output of the core should have been moved by;  out DD  M T b 4 H : c r z s
extern "C" __global__ void core_bwd(int M, int b, int T, const float* wtr, int stride, const float* HS, const float* SV, const float* DY, float* DD) {      // wtr: hidden weights turned over, strips [gate][group of 16 columns][row][16]
  __shared__ float d[H][LN]; int nb = (b + LN - 1) / LN, blk = blockIdx.x, m = blk / nb, ln = threadIdx.x % LN, gr = threadIdx.x / LN, life = (blk % nb) * LN + ln; bool on = life < b; const float4* w = (const float4*)(wtr + (size_t)m * stride); float cr[16];
#pragma unroll
  for (int i = 0; i < 16; i++) cr[i] = 0.f;
  for (int t = T - 1; t >= 0; t--) {
    size_t row = ((size_t)m * T + t) * b + life; const float *sv = SV + row * 4 * H + gr * 16, *hp = HS + (((size_t)m * (T + 1) + t) * b + life) * H + gr * 16, *dy = DY + row * H + gr * 16; float* o = DD + row * 4 * H + gr * 16; float dg[3][16]; float4 ac[4];
#pragma unroll
    for (int i = 0; i < 16; i++) { float g = 0, r = 0, z = 0, c = 0, s = 0, h0 = 0; if (on) { g = cr[i] + dy[i]; r = sv[i]; z = sv[H + i]; c = sv[2 * H + i]; s = sv[3 * H + i]; h0 = hp[i]; }
      float dc = g * (1 - z) * (1 - c * c), dz = g * (h0 - c) * z * (1 - z), ds = dc * r, dr = dc * s * r * (1 - r); if (on) { o[i] = dc; o[H + i] = dr; o[2 * H + i] = dz; o[3 * H + i] = ds; } dg[0][i] = dr; dg[1][i] = dz; dg[2][i] = ds; cr[i] = g * z; }
#pragma unroll
    for (int q = 0; q < 4; q++) ac[q] = make_float4(cr[4 * q], cr[4 * q + 1], cr[4 * q + 2], cr[4 * q + 3]);
#pragma unroll
    for (int g = 0; g < 3; g++) {
#pragma unroll
      for (int i = 0; i < 16; i++) d[gr * 16 + i][ln] = dg[g][i];
      __syncthreads(); const float4* p = w + (size_t)(g * 11 + gr) * H * 4;
      for (int c = 0; c < H; c++) { float v = d[c][ln];
#pragma unroll
        for (int q = 0; q < 4; q++) ac[q] = fma4(p[c * 4 + q], v, ac[q]); }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 16; i++) cr[i] = at4(ac, i);
  }
}

// ---- the small sheet, one thread a life.  J  N T.. rows laid M T b 38 : pre 24, gate 2, post 12 before their squash;  KY  M T b K P;  q  M T b K Q;  SS  M b T Q P the sheet before every beat;  E  M T b Q what was written
#define ONCE_ 16384
#define AON 262144
#define OPEN_ 8388608      // the core's thought finishes what its gates open wide
#define PRESENT 1048576      // with GLANCE: the core stays in the present, only the sheets are read as after a whole second
#define GLANCE 524288      // a thought is made of a whole second of the look; what stays moves on by the seconds gone by
#define LAW_ 65536
extern "C" __global__ void sheet_fwd(int M, int b, int T, const float* J, const float* KY, float* q, float* SS, float* E, const float* EL, const float* EW, const int* opts) {      // EL: time counted for the fading, EW: for the writing;  gift 16384: a write is divided by the size of the stamp;  gift 65536: a second leaves the same trace however often it is looked at
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; float S[Q * P], SA[Q * P]; bool once = opts[m] & ONCE_, law_ = (opts[m] & LAW_) && !once;      // SA: the sheet as this look's thought has it (gift 524288), S: what stays of it
  for (int i = 0; i < Q * P; i++) S[i] = 0.f;
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life; const float *j = J + row * 38, *ky = KY + row * TK * P; float pre[P], kk = 0.f; float *ss = SS + ((size_t)id * T + t) * Q * P, *o = q + row * TK * Q, *en = E + row * Q;
    bool gl = (opts[m] & GLANCE) && EL[row] < 1.f; float k1 = sig(j[25]); for (int i = 0; i < P; i++) { pre[i] = tanhf(j[i]) * .2041241452319315f; kk += pre[i] * pre[i]; } float ew = fabsf(EW[row]), g = ew == 1.f ? 2.f * sig(j[24]) : 2.f * (1.f - kept(-j[24], ew)), k = kept(j[25], EL[row]); if (once) g *= .5f / (kk + .02f); if (law_ && ew != 1.f) { float k_ = fmaxf(kk, 1e-8f), a = 2.f * sig(j[24]) * k_, lu = a < .95f ? log1pf(-a) : -2.995732273553991f; g = (-expm1f(ew * lu) + fmaxf(a - .95f, 0.f) * ew * expf((ew - 1.f) * lu)) / k_; }
    for (int r = 0; r < Q; r++) { float e = tanhf(j[26 + r]); for (int i = 0; i < P; i++) { ss[r * P + i] = S[r * P + i]; e -= S[r * P + i] * pre[i]; } float e1 = e * 2.f * sig(j[24]); e *= g; en[r] = e; for (int i = 0; i < P; i++) { float s0 = S[r * P + i]; S[r * P + i] = s0 * k + e * pre[i]; if (gl) SA[r * P + i] = s0 * k1 + e1 * pre[i]; } } const float* Z = gl ? SA : S;
    for (int c = 0; c < TK; c++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += Z[r * P + i] * ky[c * P + i]; o[c * Q + r] = s; }
  }
}
// dq in, dJ and dKY out
extern "C" __global__ void sheet_bwd(int M, int b, int T, const float* J, const float* KY, const float* SS, const float* E, const float* dq, float* dJ, float* dKY, const float* EL, const float* EW, float* dE, const int* opts) {      // dE  M T b 2: what the time counted for keeping and for writing should have been moved by
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; float B[Q * P]; bool once = opts[m] & ONCE_, law_ = (opts[m] & LAW_) && !once;      // B: what the sheet after this beat should have been moved by
  for (int i = 0; i < Q * P; i++) B[i] = 0.f;
  for (int t = T - 1; t >= 0; t--) {
    size_t row = ((size_t)m * T + t) * b + life; const float *j = J + row * 38, *ky = KY + row * TK * P, *ss = SS + ((size_t)id * T + t) * Q * P, *en = E + row * Q, *d = dq + row * TK * Q; float *oj = dJ + row * 38, *ok = dKY + row * TK * P; float pre[P], dpre[P], kk = 0.f; for (int i = 0; i < P; i++) { pre[i] = tanhf(j[i]) * .2041241452319315f; dpre[i] = 0.f; kk += pre[i] * pre[i]; }
    float ew = fabsf(EW[row]), e0 = EL[row], sg = sig(j[24]), k = kept(j[25], e0), dk = 0.f, dg = 0.f, g, gj, gk = 0.f, ge, soft = -lsig(-j[24]);      // g and how it follows the gate (gj), the size of the stamp (gk) and the time counted (ge);  dg: what g should have been moved by
    if (law_ && ew != 1.f) { float k_ = fmaxf(kk, 1e-8f), a = 2.f * sg * k_, lu = a < .95f ? log1pf(-a) : -2.995732273553991f, ov = fmaxf(a - .95f, 0.f), sl = ew * expf((ew - 1.f) * lu); g = (-expm1f(ew * lu) + ov * sl) / k_; gj = sl * 2.f * sg * (1.f - sg); gk = (sl * 2.f * sg - g) / k_; ge = (-expf(ew * lu) * lu + ov * expf((ew - 1.f) * lu) * (1.f + ew * lu)) / k_; }
    else { float qe = ew == 1.f ? sig(-j[24]) : kept(-j[24], ew), size = once ? .5f / (kk + .02f) : 1.f; g = ew == 1.f ? 2.f * sg * size : 2.f * (1.f - qe) * size; gj = 2.f * ew * qe * sg * size; ge = 2.f * qe * soft * size; if (once) gk = -g / (kk + .02f); }
    if ((opts[m] & GLANCE) && e0 < 1.f) {      // two sheets after this look: the one thought with (whole step: g1, k1), from which was read, and the one that stays (g, k), on which what comes later rests
      float g1 = 2.f * sg, k1 = sig(j[25]), dk1 = 0.f, dg1 = 0.f, rw[Q]; for (int r = 0; r < Q; r++) { rw[r] = tanhf(j[26 + r]); for (int i = 0; i < P; i++) rw[r] -= ss[r * P + i] * pre[i]; }
      for (int c = 0; c < TK; c++) for (int i = 0; i < P; i++) { float s = 0; for (int r = 0; r < Q; r++) s += (ss[r * P + i] * k1 + g1 * rw[r] * pre[i]) * d[c * Q + r]; ok[c * P + i] = s; }
      for (int r = 0; r < Q; r++) {
        float R[P], wr = 0.f, wb = 0.f, po = tanhf(j[26 + r]); for (int i = 0; i < P; i++) { R[i] = 0.f; for (int c = 0; c < TK; c++) R[i] += d[c * Q + r] * ky[c * P + i]; wr += R[i] * pre[i]; wb += B[r * P + i] * pre[i]; dk1 += R[i] * ss[r * P + i]; dk += B[r * P + i] * ss[r * P + i]; }
        float u = g1 * wr + g * wb; dg1 += wr * rw[r]; dg += wb * rw[r]; oj[26 + r] = u * (1 - po * po); for (int i = 0; i < P; i++) { dpre[i] += (R[i] * g1 + B[r * P + i] * g) * rw[r] - u * ss[r * P + i]; B[r * P + i] = R[i] * k1 + B[r * P + i] * k - u * pre[i]; }
      }
      oj[24] = dg1 * g1 * (1.f - sg); oj[25] = dk1 * k1 * (1.f - k1);
    } else {
    oj[24] = oj[25] = 0.f; for (int c = 0; c < TK; c++) for (int i = 0; i < P; i++) { float s = 0; for (int r = 0; r < Q; r++) s += (ss[r * P + i] * k + en[r] * pre[i]) * d[c * Q + r]; ok[c * P + i] = s; }
    for (int r = 0; r < Q; r++) {
      for (int c = 0; c < TK; c++) { float v = d[c * Q + r]; for (int i = 0; i < P; i++) B[r * P + i] += v * ky[c * P + i]; }
      float po = tanhf(j[26 + r]), raw = po, dw = 0.f; for (int i = 0; i < P; i++) { raw -= ss[r * P + i] * pre[i]; dw += B[r * P + i] * pre[i]; dpre[i] += B[r * P + i] * en[r]; dk += B[r * P + i] * ss[r * P + i]; }
      dg += dw * raw; oj[26 + r] = g * dw * (1 - po * po); for (int i = 0; i < P; i++) { dpre[i] -= g * ss[r * P + i] * dw; B[r * P + i] = B[r * P + i] * k - g * dw * pre[i]; }
    } }
    for (int i = 0; i < P; i++) { float q = pre[i] * 4.898979485566356f; oj[i] = (dpre[i] + 2.f * pre[i] * gk * dg) * .2041241452319315f * (1 - q * q); } oj[24] += dg * gj; oj[25] += dk * k * e0 * sig(-j[25]); dE[row * 2] = dk * k * lsig(j[25]); dE[row * 2 + 1] = dg * ge;
  }
}

// ---- how much better than foreseen every act turned out, one thread a life (flock.learn, first lines)
extern "C" __global__ void gae(int M, int n, int T, const float* R, const float* V, const unsigned char* mk, const float* gams, float lam, float* adv, const float* DT) {      // DT: how long until the next look; the look ahead shortens by the second
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * n) return; int m = id / n, j = id % n; float last = 0, nv = 0, on = 0, gam = gams[m];
  for (int t = T - 1; t >= 0; t--) { size_t r = ((size_t)m * T + t) * n + j; float gd = DT[r] == 1.f ? gam : powf(gam, DT[r]), ld = DT[r] == 1.f ? lam : powf(lam, DT[r]), d = R[r] * 10 + gd * nv * on - V[r]; last = d + gd * ld * last * on; adv[r] = last; nv = V[r]; on = mk[r] & 1; }
}

// ---- the core one beat at a time, the big products left to the card's own library (12-25 00:05). A block = one life, a thread = one cell
#define HX (3 * H + 3)      // the core's inputs and three more: the gates by which a look counts for more than its seconds (gift 32768)
#define HD (4 * H + 3)
#define EVENT 32768
#define SLOW 131072
// EC  M T b 7: the time counted by the core, by what is kept, by what is written | the three gates | how much there is to add
extern "C" __global__ void cell_fwd(int M, int b, int T, int t, const float* XW, const float* hw, float* HS, float* HA, float* SV, const float* EL, float* EC, const int* opts) {      // HS: what stays, handed on to the next look;  HA: what is thought at this one (the same but for births with gift 524288 at looks less than a second after the last)
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life, rh = ((size_t)m * (T + 1) + t) * b + life; const float *x = XW + rt * HX + i, *q = hw + (size_t)row * HX + i; float *sv = SV + rt * 4 * H + i, el = EL[rt], c_[3] = {el, el, el}, s_[3] = {0, 0, 0}, more = opts[m] & EVENT ? fmaxf(1.f - el, 0.f) : 0.f;
  if (more > 0) for (int k = 0; k < 3; k++) if (k != 1 || !(opts[m] & SLOW)) { s_[k] = sig(XW[rt * HX + 3 * H + k] + hw[(size_t)row * HX + 3 * H + k]); c_[k] = el + more * s_[k]; }
  if (i == 0) { float* o = EC + rt * 7; for (int k = 0; k < 3; k++) { o[k] = c_[k]; o[3 + k] = s_[k]; } o[6] = more; }
  float s = q[2 * H], r = sig(x[0] + q[0]), a = x[H] + q[H], o1 = (opts[m] & AON) && c_[0] < 1.f ? sig(-a) : 0.f, z = kept(a, c_[0] + (1.f - c_[0]) * o1 * o1), c = tanhf(x[2 * H] + r * s), o = HS[rh * H + i]; sv[0] = r; sv[H] = lsig(a); sv[2 * H] = c; sv[3 * H] = s; HS[(rh + b) * H + i] = c + z * (o - c); float ow = sig(-a); HA[rt * H + i] = (opts[m] & GLANCE) && (opts[m] & OPEN_) && el < 1.f ? c + kept(a, el + (1.f - el) * ow * ow) * (o - c) : (opts[m] & GLANCE) && !(opts[m] & PRESENT) && el < 1.f ? c + sig(a) * (o - c) : c + z * (o - c);
}
extern "C" __global__ void cell_bwd(int M, int b, int T, int t, const float* HS, const float* SV, const float* DY, const float* cr, float* gz, float* DD, const float* EC, const int* opts) {      // cr: what comes back from the beat after; gz: the part that goes straight on.  DD  M T b HD: c r z s, then the three gates (the last two are filled in before)
  __shared__ float acc[H];
  int row = blockIdx.x, i = threadIdx.x; if (row >= M * b) return; int m = row / b, life = row % b; size_t rt = ((size_t)m * T + t) * b + life; const float* sv = SV + rt * 4 * H + i; float e0 = EC[rt * 7], r = sv[0], lz = sv[H], op_ = -expm1f(lz), o2 = (opts[m] & AON) && e0 < 1.f ? op_ * op_ : 0.f, ec = e0 + (1.f - e0) * o2, z = expf(ec * lz), c = sv[2 * H], s = sv[3 * H], h0 = HS[(((size_t)m * (T + 1) + t) * b + life) * H + i], g = cr[(size_t)row * H + i], ga = DY[rt * H + i], z1 = expf(lz); bool wide = (opts[m] & GLANCE) && (opts[m] & OPEN_) && e0 < 1.f; if (!wide && !((opts[m] & GLANCE) && !(opts[m] & PRESENT) && e0 < 1.f)) { g += ga; ga = 0.f; } float et = wide ? e0 + (1.f - e0) * op_ * op_ : 1.f, zt = wide ? expf(et * lz) : z1, dt_ = wide ? et * op_ - 2.f * (1.f - e0) * op_ * op_ * z1 * lz : op_; float dc = (g * -expm1f(ec * lz) + ga * (wide ? -expm1f(et * lz) : op_)) * (1 - c * c); float *o = DD + rt * HD + i;
  o[0] = dc; o[H] = dc * s * r * (1 - r); o[2 * H] = (h0 - c) * (g * z * (ec * op_ - (o2 > 0.f ? 2.f * (1.f - e0) * o2 * z1 * lz : 0.f)) + ga * zt * dt_); o[3 * H] = dc * r; gz[(size_t)row * H + i] = g * z + ga * zt;
  if (opts[m] & EVENT) { acc[i] = g * (h0 - c) * z * lz * (1.f - o2); __syncthreads(); if (i == 0) { float gc = 0; for (int k = 0; k < H; k++) gc += acc[k]; const float* e = EC + rt * 7; o[4 * H] = gc * e[3] * (1 - e[3]) * e[6]; } } else if (i == 0) o[4 * H] = 0.f;
}
// ---- wishes, worth, foresight and what each should have been moved by. A block = one beat of one life, a thread = one of the 128 units
extern "C" __global__ void top(int total, int N, float* ZU, float* ZK, const float* where, const float* tw, const float* tb, const float* aw, const float* ab, const unsigned char* hand, const unsigned char* act, const float* lp0, const float* adv, const float* ret, const float* R, const unsigned char* mk, const float* cnt, float clip, float FIRM, float* DZU, float* DZK, float* DO, const int* rests, const float* LD, float* DLD) {      // rests: bit 0 rest is weighed too, bit 1 where acts lead is learnt: LD, DLD  beat x 4 x 4
       // TK: how many are weighed, the three things and, where rest is an episode too (gift 1024), rest

  // ZU  beat x 385: ctx part, act part, worth, gain;  ZK  beat x 3 x 128: see and read part.  ZU's act part and ZK come back squashed.  tw 2 x 128, aw 8 x 128 a birth;  DO  beat x 14: things 3 x 2, acts 4 x 2
  __shared__ float P_[2 * TK + 8][128]; __shared__ float O[2 * TK + 8]; int row = blockIdx.x, i = threadIdx.x; if (row >= total) return; int m = row / N; float *zu = ZU + (size_t)row * 385, *zk = ZK + (size_t)row * (TK * 128), *dz = DZU + (size_t)row * 385, *dk = DZK + (size_t)row * (TK * 128), *od = DO + (size_t)row * (2 * TK + 8); float z0 = zu[i], s = tanhf(zu[128 + i]), tg = tanhf(zu[257 + i]), gn = 1.f + tg, tk[TK]; const float *w0 = tw + (size_t)m * 256 + i, *a0 = aw + (size_t)m * 1024 + i;
#pragma unroll
  for (int k = 0; k < TK; k++) { tk[k] = k < 3 || (rests[m] & 1) ? tanhf(z0 + zk[k * 128 + i] + where[((size_t)m * TK + k) * 128 + i]) : 0.f; P_[2 * k][i] = tk[k] * gn * w0[0]; P_[2 * k + 1][i] = tk[k] * gn * w0[128]; }
#pragma unroll
  for (int c = 0; c < 8; c++) P_[2 * TK + c][i] = s * a0[c * 128];
  __syncthreads();
  if (i < 2 * TK + 8) { float q = 0; for (int j = 0; j < 128; j++) q += P_[i][j]; O[i] = q + (i < 2 * TK ? (i < 6 || (rests[m] & 1) ? tb[m * 2 + (i & 1)] : 0.f) : ab[m * 8 + i - 2 * TK]); } __syncthreads();
  if (i == 0) {
    float o[4], f[4], d[2 * TK + 8]; bool four = TK > 3 && (rests[m] & 1); int kn = four ? TK : 3; bool ln = rests[m] & 2; int map[4], h = hand[row], a = act[row], tr = mk[row] >> 4;      // tr: which acts were already tried in this life (all of them for a birth whose map is born sure)
     for (int c = 0; c < 4; c++) { map[c] = h >> 2 * c & 3; o[c] = O[2 * TK + 2 * c]; f[c] = O[2 * TK + 1 + 2 * c]; if (ln) { for (int k = 0; k < kn; k++) { float u = LD[(size_t)row * 16 + c * 4 + k]; o[c] += u * O[2 * k]; f[c] += u * O[2 * k + 1]; } } else if (tr >> c & 1) { if (map[c] < kn) { o[c] += O[2 * map[c]]; f[c] += O[2 * map[c] + 1]; } } else for (int k = 0; k < kn; k++) { float u = k == c ? .7f : .1f; o[c] += u * O[2 * k]; f[c] += u * O[2 * k + 1]; } }
    float w = (mk[row] & 1) / cnt[m], mean = .25f * (o[0] + o[1] + o[2] + o[3]), nn = 0, l[4]; for (int c = 0; c < 4; c++) { l[c] = o[c] - mean; nn += l[c] * l[c]; } float sc = FIRM > 0 ? 1.f / sqrtf(1.f + nn / (FIRM * FIRM)) : 1.f, mx = -1e30f, sm = 0, p[4]; for (int c = 0; c < 4; c++) mx = fmaxf(mx, l[c] * sc); for (int c = 0; c < 4; c++) { p[c] = expf(l[c] * sc - mx); sm += p[c]; } for (int c = 0; c < 4; c++) p[c] /= sm;
    float k = expf(l[a] * sc - mx - logf(sm) - lp0[row]), ad = adv[row], kc = fminf(fmaxf(k, 1 - clip), 1 + clip), g = (kc == k || k * ad < kc * ad) ? -w * ad * k : 0.f, G[4], lg = 0, dm = 0; for (int c = 0; c < 4; c++) { G[c] = g * ((c == a) - p[c]); lg += l[c] * G[c]; }
    for (int c = 0; c < 4; c++) { G[c] = FIRM > 0 ? sc * G[c] - l[c] * sc * sc * sc / (FIRM * FIRM) * lg : G[c]; dm += .25f * G[c]; } for (int j = 0; j < 2 * TK + 8; j++) d[j] = 0; for (int c = 0; c < 4; c++) d[2 * TK + 2 * c] = G[c] - dm; d[2 * TK + 1 + 2 * a] = 2 * w * (f[a] - 10 * R[row]);
    for (int c = 0; c < 4; c++) if (ln) for (int k = 0; k < 4; k++) { float u = LD[(size_t)row * 16 + c * 4 + k], dw = d[2 * TK + 2 * c], df = d[2 * TK + 1 + 2 * c]; DLD[(size_t)row * 16 + c * 4 + k] = k < kn ? dw * O[2 * k] + df * O[2 * k + 1] : 0.f; if (k < kn) { d[2 * k] += u * dw; d[2 * k + 1] += u * df; } } else if (tr >> c & 1) { if (map[c] < kn) { d[2 * map[c]] += d[2 * TK + 2 * c]; d[2 * map[c] + 1] += d[2 * TK + 1 + 2 * c]; } } else for (int k = 0; k < kn; k++) { float u = k == c ? .7f : .1f; d[2 * k] += u * d[2 * TK + 2 * c]; d[2 * k + 1] += u * d[2 * TK + 1 + 2 * c]; } for (int j = 0; j < 2 * TK + 8; j++) { O[j] = d[j]; od[j] = d[j]; } dz[256] = w * (zu[256] - ret[row]);
  }
  __syncthreads(); float sum = 0, dg = 0;
#pragma unroll
  for (int k = 0; k < TK; k++) { float v = w0[0] * O[2 * k] + w0[128] * O[2 * k + 1], q = k < 3 || (rests[m] & 1) ? (1 - tk[k] * tk[k]) * gn * v : 0.f; dg += tk[k] * v; dk[k * 128 + i] = q; zk[k * 128 + i] = tk[k] * gn; sum += q; } dz[257 + i] = dg * (1 - tg * tg); dz[i] = sum; sum = 0;
#pragma unroll
  for (int c = 0; c < 8; c++) sum += a0[c * 128] * O[2 * TK + c];
  dz[128 + i] = sum * (1 - s * s); zu[128 + i] = s;
}

// ---- what is recalled goes back into the core (gift 16, 12-25 03:10): core and sheet take turns, one beat at a launch, one thread a life.
//      J, dJ: this beat only, M b 62 (38 for the sheet, then 24: the core's own question for the next beat, gift 32);  S_, B_: M b Q P, the sheet as it stands and what it should have been moved by;  RQ: M T b 48, the answers for the things in view (36) and to its own question (12) before the core hears of them;  dR: M b 48, what the answers heard at beat t + 1 should have been moved by
extern "C" __global__ void turn_fwd(int M, int b, int T, int t, const float* J, const float* KY, float* S_, float* q, float* SS, float* E, float* RQ) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; size_t row = ((size_t)m * T + t) * b + life; float S[Q * P], *sp = S_ + (size_t)id * Q * P; for (int i = 0; i < Q * P; i++) S[i] = sp[i];
  const float *j = J + (size_t)id * 62, *ky = KY + row * K * P; float pre[P]; float *ss = SS + ((size_t)id * T + t) * Q * P, *o = q + row * K * Q, *en = E + row * Q;
  for (int i = 0; i < P; i++) pre[i] = tanhf(j[i]) * .2041241452319315f; float g = 2.f * sig(j[24]), k = sig(j[25]);
  for (int r = 0; r < Q; r++) { float e = tanhf(j[26 + r]); for (int i = 0; i < P; i++) { ss[r * P + i] = S[r * P + i]; e -= S[r * P + i] * pre[i]; } e *= g; en[r] = e; for (int i = 0; i < P; i++) S[r * P + i] = S[r * P + i] * k + e * pre[i]; }
  for (int c = 0; c < K; c++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * ky[c * P + i]; o[c * Q + r] = s; }
  if (t + 1 < T) { const float* kn = ky + (size_t)b * K * P; float* rq = RQ + (row + b) * (K * Q + Q); for (int c = 0; c < K; c++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * kn[c * P + i]; rq[c * Q + r] = s; } for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * j[38 + i]; rq[K * Q + r] = s; } }
  for (int i = 0; i < Q * P; i++) sp[i] = S[i];
}
extern "C" __global__ void turn_bwd(int M, int b, int T, int t, const float* J, const float* KY, const float* SS, const float* E, const float* dq, const float* dR, float* B_, float* dJ, float* dKY) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; size_t row = ((size_t)m * T + t) * b + life; float B[Q * P], *bp = B_ + (size_t)id * Q * P; for (int i = 0; i < Q * P; i++) B[i] = bp[i];
  if (t + 1 < T) { const float *kn = KY + (row + b) * K * P, *sn = SS + ((size_t)id * T + t + 1) * Q * P, *d = dR + (size_t)id * (K * Q + Q), *kq = J + (size_t)id * 62 + 38; float *on = dKY + (row + b) * K * P, *oq = dJ + (size_t)id * 62 + 38; for (int c = 0; c < K; c++) for (int r = 0; r < Q; r++) { float v = d[c * Q + r]; for (int i = 0; i < P; i++) { B[r * P + i] += v * kn[c * P + i]; on[c * P + i] += v * sn[r * P + i]; } }
    for (int i = 0; i < P; i++) oq[i] = 0.f; for (int r = 0; r < Q; r++) { float v = d[K * Q + r]; for (int i = 0; i < P; i++) { B[r * P + i] += v * kq[i]; oq[i] += v * sn[r * P + i]; } } }
  else for (int i = 0; i < P; i++) dJ[(size_t)id * 62 + 38 + i] = 0.f;
  const float *j = J + (size_t)id * 62, *ky = KY + row * K * P, *ss = SS + ((size_t)id * T + t) * Q * P, *en = E + row * Q, *d = dq + row * K * Q; float *oj = dJ + (size_t)id * 62, *ok = dKY + row * K * P; float pre[P], dpre[P]; for (int i = 0; i < P; i++) { pre[i] = tanhf(j[i]) * .2041241452319315f; dpre[i] = 0.f; } float sg = sig(j[24]), g = 2.f * sg, k = sig(j[25]), dk = 0.f, dg = 0.f;
  for (int c = 0; c < K; c++) for (int i = 0; i < P; i++) { float s = 0; for (int r = 0; r < Q; r++) s += (ss[r * P + i] * k + en[r] * pre[i]) * d[c * Q + r]; ok[c * P + i] = s; }
  for (int r = 0; r < Q; r++) {
    for (int c = 0; c < K; c++) { float v = d[c * Q + r]; for (int i = 0; i < P; i++) B[r * P + i] += v * ky[c * P + i]; }
    float dw = 0.f; for (int i = 0; i < P; i++) { dw += B[r * P + i] * pre[i]; dpre[i] += B[r * P + i] * en[r]; dk += B[r * P + i] * ss[r * P + i]; }
    dg += dw * en[r]; float po = tanhf(j[26 + r]); oj[26 + r] = g * dw * (1 - po * po); for (int i = 0; i < P; i++) { dpre[i] -= g * ss[r * P + i] * dw; B[r * P + i] = B[r * P + i] * k - g * dw * pre[i]; }
  }
  for (int i = 0; i < P; i++) { float q = pre[i] * 4.898979485566356f; oj[i] = dpre[i] * .2041241452319315f * (1 - q * q); } oj[24] = dg * (1 - sg); oj[25] = dk * k * (1 - k); for (int i = 0; i < Q * P; i++) bp[i] = B[i];
}
