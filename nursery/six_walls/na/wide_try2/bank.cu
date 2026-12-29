// The joined bank (gift 268435456, 12-25 14:45): the second memory as sixteen sheets of twelve cells.  Every sheet is written under its own stamp with the same content, foresees that content by itself and is mended by its own error; how badly it foresaw is remembered, fading by the second, and what is read is the answers of all, weighed by who foresaw best lately.  No push flows through that remembering.
// A block = 8 lives x 16 sheets
#define Q 12
#ifndef GB
#define GB 16
#endif
#define CB 12
#define PB (GB * CB)
#ifndef TK
#define TK 4
#endif
#define JB (PB + 14)
#define LIV (128 / GB)
#define GLANCE 524288
#define LAMB .98f
#define KG 1.7320508075688772f      // a question is as loud as this times its key of length one
#define F_ __device__ __forceinline__
#define MEND 134217728
F_ float mended(float k, float dt) { if (dt >= 1.f) return 1.f; float L = 2.f * logf(fminf(fmaxf(fabsf(k), 1e-6f), .999999f)); return expm1f(L) / expm1f(L / dt); }      // of the error a whole second would have counted, the share this look counts for: k, what is left of the error after it; the shares of a second cut into looks add up to one
F_ float sig(float x) { return 1.f / (1.f + expf(-x)); }
F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }
F_ float kept(float x, float dt) { return dt == 1.f ? sig(x) : expf(dt * lsig(x)); }
// J  M T b 206: stamp 192 (ready), gates 2, content 12 (these before their squash);  KY  M T b TK 192;  did  M T b;  q  M T b TK 12;  SS  M b T 8 12 12 the bank before every look;  LR  M T b 8 how badly each foresaw lately
extern "C" __global__ void bank_fwd(int M, int b, int T, const float* J, const float* KY, const float* pace, const float* trust, const float* did, float* q, float* SS, float* LR, const float* EL, const float* EW, const int* opts) {
  __shared__ float SQ[LIV][GB][TK * Q]; __shared__ float SL[LIV][GB]; int l = threadIdx.x / GB, g = threadIdx.x % GB, id = blockIdx.x * LIV + l; bool on = id < M * b; int m = on ? id / b : 0, life = on ? id % b : 0; float S[Q * CB], SA[Q * CB], R = 0.f;
  for (int i = 0; i < Q * CB; i++) S[i] = 0.f; float pw = pace[m * 2 * GB + g], pk = pace[m * 2 * GB + GB + g], sh = expf(trust[m * (1 + GB)]), pr = trust[m * (1 + GB) + 1 + g];
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life;
    if (on) {
      const float *j = J + row * JB, *ky = KY + row * TK * PB + g * CB; float pre[CB]; for (int i = 0; i < CB; i++) pre[i] = j[g * CB + i]; float el = EL[row], ew = fabsf(EW[row]), lw = j[PB] + pw, lk = j[PB + 1] + pk, sw = 2.f * sig(lw), sk = sig(lk), gw = ew == 1.f ? sw : 2.f * (1.f - kept(-lw, ew)), gk = kept(lk, el), bad = 0.f; bool gl = (opts[m] & GLANCE) && el < 1.f; float* ss = SS + (((size_t)id * T + t) * GB + g) * Q * CB;
      for (int r = 0; r < Q; r++) { float e = tanhf(j[PB + 2 + r]); for (int i = 0; i < CB; i++) e -= S[r * CB + i] * pre[i]; bad += e * e; for (int i = 0; i < CB; i++) { float s0 = S[r * CB + i]; ss[r * CB + i] = s0; S[r * CB + i] = s0 * gk + gw * e * pre[i]; if (gl) SA[r * CB + i] = s0 * sk + sw * e * pre[i]; } } const float* Z = gl ? SA : S;
      R = (el == 1.f ? LAMB : powf(LAMB, el)) * R + did[row] * (opts[m] & MEND ? mended(1.f - gw, el) : fminf(el, 1.f)) * bad / Q; 
#ifdef GIVEN      // how much every sheet was heard is told by the life as it was lived; nothing is pushed through it
      SL[l][g] = LR[row * GB + g];
#else
      if (opts[m] >= 0) LR[row * GB + g] = R; SL[l][g] = pr - sh * LR[row * GB + g];
#endif
           // births with the gift FOOD (below 0) bring their reckoning with them, as lived
      for (int c = 0; c < TK; c++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < CB; i++) s += Z[r * CB + i] * ky[c * PB + i]; SQ[l][g][c * Q + r] = s * KG; }
    }
    __syncthreads();
    if (on) { float w[GB], mx = -1e30f, sm = 0; 
#ifdef GIVEN
    for (int h = 0; h < GB; h++) w[h] = SL[l][h]; sm = 1.f;
#else
    for (int h = 0; h < GB; h++) mx = fmaxf(mx, SL[l][h]); for (int h = 0; h < GB; h++) { w[h] = expf(SL[l][h] - mx); sm += w[h]; }
#endif
    for (int i = g; i < TK * Q; i += GB) { float s = 0; for (int h = 0; h < GB; h++) s += w[h] * SQ[l][h][i]; q[row * TK * Q + i] = s / sm; } }
    __syncthreads();
  }
}
// dq in;  dJ  M T b 110 (the two gates are left at 0), dKY, dG  M T b 8 2: what each sheet's two gates should have been moved by, dW  M T b 16: each sheet's standing at birth, and the sharpness
extern "C" __global__ void bank_bwd(int M, int b, int T, const float* J, const float* KY, const float* pace, const float* trust, const float* SS, const float* LR, const float* dq, float* dJ, float* dKY, float* dG, float* dW, const float* EL, const float* EW, const int* opts) {
  __shared__ float SP[LIV][GB][Q]; __shared__ float SX[LIV][GB]; int l = threadIdx.x / GB, g = threadIdx.x % GB, id = blockIdx.x * LIV + l; bool on = id < M * b; int m = on ? id / b : 0, life = on ? id % b : 0; float B[Q * CB];
  for (int i = 0; i < Q * CB; i++) B[i] = 0.f; float pw = pace[m * 2 * GB + g], pk = pace[m * 2 * GB + GB + g], sh = expf(trust[m * (1 + GB)]); const float* pr = trust + m * (1 + GB) + 1;
  for (int t = T - 1; t >= 0; t--) {
    size_t row = ((size_t)m * T + t) * b + life; float wg = 0.f, X = 0.f;
    if (on) {
      const float *j = J + row * JB, *ky = KY + row * TK * PB + g * CB, *ss = SS + (((size_t)id * T + t) * GB + g) * Q * CB, *d = dq + row * TK * Q, *lr = LR + row * GB; float *oj = dJ + row * JB, *ok = dKY + row * TK * PB + g * CB;
      float mx = -1e30f, sm = 0; 
#ifdef GIVEN
      wg = lr[g];
#else
      for (int h = 0; h < GB; h++) mx = fmaxf(mx, pr[h] - sh * lr[h]); for (int h = 0; h < GB; h++) sm += expf(pr[h] - sh * lr[h] - mx); wg = expf(pr[g] - sh * lr[g] - mx) / sm;
#endif
     
      float pre[CB], dpre[CB]; for (int i = 0; i < CB; i++) { pre[i] = j[g * CB + i]; dpre[i] = 0.f; } float el = EL[row], ew = fabsf(EW[row]), lw = j[PB] + pw, lk = j[PB + 1] + pk, sg = sig(lw), g1 = 2.f * sg, k1 = sig(lk), qe = ew == 1.f ? sig(-lw) : kept(-lw, ew), gw = ew == 1.f ? g1 : 2.f * (1.f - qe), gj = 2.f * ew * qe * sg, k = kept(lk, el), dk = 0, dg = 0, dk1 = 0, dg1 = 0; bool gl = (opts[m] & GLANCE) && el < 1.f; float gr = gl ? g1 : gw, kr = gl ? k1 : k, okc[TK][CB]; for (int c = 0; c < TK; c++) for (int i = 0; i < CB; i++) okc[c][i] = 0.f;
      for (int r = 0; r < Q; r++) {
        float po = tanhf(j[PB + 2 + r]), rw = po, R[CB], wr = 0, wb = 0; for (int i = 0; i < CB; i++) rw -= ss[r * CB + i] * pre[i];
        for (int i = 0; i < CB; i++) { float z = ss[r * CB + i] * kr + gr * rw * pre[i], s = 0; for (int c = 0; c < TK; c++) { float dc = wg * d[c * Q + r] * KG; s += dc * ky[c * PB + i]; okc[c][i] += dc * z; } R[i] = s; }
        if (!gl) for (int i = 0; i < CB; i++) { B[r * CB + i] += R[i]; R[i] = 0.f; }
        for (int i = 0; i < CB; i++) { wr += R[i] * pre[i]; wb += B[r * CB + i] * pre[i]; dk1 += R[i] * ss[r * CB + i]; dk += B[r * CB + i] * ss[r * CB + i]; }
        float u = g1 * wr + gw * wb; dg1 += wr * rw; dg += wb * rw; SP[l][g][r] = u * (1 - po * po); for (int i = 0; i < CB; i++) { dpre[i] += (R[i] * g1 + B[r * CB + i] * gw) * rw - u * ss[r * CB + i]; B[r * CB + i] = R[i] * k1 + B[r * CB + i] * k - u * pre[i]; }
      }
      for (int c = 0; c < TK; c++) for (int i = 0; i < CB; i++) { ok[c * PB + i] = okc[c][i]; X += okc[c][i] * ky[c * PB + i]; } for (int i = 0; i < CB; i++) oj[g * CB + i] = dpre[i];
      dG[(row * GB + g) * 2] = dg1 * g1 * (1.f - sg) + dg * gj; dG[(row * GB + g) * 2 + 1] = dk1 * k1 * (1.f - k1) + dk * k * el * sig(-lk); SX[l][g] = X;
    }
    __syncthreads();
    if (on) { float tot = 0; for (int h = 0; h < GB; h++) tot += SX[l][h]; float da = X - wg * tot; 
#ifdef GIVEN
    da = 0.f;
#endif
    dW[row * 2 * GB + g] = da; dW[row * 2 * GB + GB + g] = -sh * LR[row * GB + g] * da; float* oj = dJ + row * JB + PB; if (g < 2) oj[g] = 0.f; for (int r = g; r < Q; r += GB) { float s = 0; for (int h = 0; h < GB; h++) s += SP[l][h][r]; oj[2 + r] = s; } }
    __syncthreads();
  }
}
