// Where an act leads, learnt (gift 536870912, 12-25 14:50): a table act x end that starts every life at what childhood taught to expect (L0, learnt; thrown nearly even at birth), moves toward where the act has just led by a learnt share (rate), and slides back to what was expected at a learnt pace (keep, by the second).
// X  M T b 51: 42..45 where the hand was, 46..49 which act; EL  M T b seconds since the look before; L0  M 16; RK  M 2 rate and keep before their squash; L  M T b 16
#define NX 51
#define F_ __device__ __forceinline__
F_ float sig(float x) { return 1.f / (1.f + expf(-x)); }
F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }
F_ float kept(float x, float dt) { return dt == 1.f ? sig(x) : expf(dt * lsig(x)); }
// the hand that doubts itself (12-30, give_doubt.py): D what she had learnt before this look ; s how sure of another end than the one that came (all she has learnt of her hands is put down by it), off how wrong altogether (so much of what came is taken for the truth at once)
F_ void doubt_(const float* x, const float* l0, const float* D, float* s, float* off) {
  *s = *off = 0.f; for (int a = 0; a < 4; a++) if (x[46 + a] > 0) { float hi = -1e9f, got = 0.f, top = -1e9f, put = 0.f; for (int e = 0; e < 4; e++) { float d = D[a * 4 + e], w = l0[a * 4 + e] + d; hi = fmaxf(hi, d); got += d * x[42 + e]; top = fmaxf(top, w); put += w * x[42 + e]; } *s = fminf(fmaxf(hi - fmaxf(got, 0.f), 0.f), 1.f); *off = fminf(fmaxf(top - put, 0.f), 1.f); }
}
extern "C" __global__ void lead_fwd(int M, int b, int T, const float* X, const float* EL, const float* L0, const float* RK, float* L) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; const float* l0 = L0 + m * 16; float r = sig(RK[2 * m]), D[16]; for (int i = 0; i < 16; i++) D[i] = 0.f;
  for (int t = 0; t < T; t++) { size_t row = ((size_t)m * T + t) * b + life; const float* x = X + row * NX; float kp = kept(RK[2 * m + 1], EL[row]); float s, off; doubt_(x, l0, D, &s, &off); float q = r + (1.f - r) * off; for (int i = 0; i < 16; i++) D[i] *= kp * (1.f - s);
    for (int a = 0; a < 4; a++) if (x[46 + a] > 0) for (int e = 0; e < 4; e++) D[a * 4 + e] += q * (x[42 + e] - l0[a * 4 + e] - D[a * 4 + e]); for (int i = 0; i < 16; i++) L[row * 16 + i] = l0[i] + D[i]; }
}
// dL in;  G  M b 18: the push on L0, on the rate, on the pace, one row a life
extern "C" __global__ void lead_bwd(int M, int b, int T, const float* X, const float* EL, const float* L0, const float* RK, const float* L, const float* dL, float* G) {
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b; const float* l0 = L0 + m * 16; float r = sig(RK[2 * m]), B[16], g0[16], gr = 0.f, gk = 0.f; for (int i = 0; i < 16; i++) B[i] = g0[i] = 0.f;
  for (int t = T - 1; t >= 0; t--) { size_t row = ((size_t)m * T + t) * b + life; const float *x = X + row * NX, *d = dL + row * 16, *was = t ? L + (row - b) * 16 : 0; float el = EL[row], kp = kept(RK[2 * m + 1], el), dk = 0.f, D[16], s, off; for (int i = 0; i < 16; i++) { B[i] += d[i]; g0[i] += d[i]; D[i] = was ? was[i] - l0[i] : 0.f; } doubt_(x, l0, D, &s, &off); float q = r + (1.f - r) * off; for (int i = 0; i < 16; i++) D[i] *= 1.f - s;
    for (int a = 0; a < 4; a++) if (x[46 + a] > 0) for (int e = 0; e < 4; e++) { int i = a * 4 + e; gr += B[i] * (x[42 + e] - l0[i] - kp * D[i]) * (1.f - off); g0[i] -= q * B[i]; B[i] *= 1.f - q; }
    for (int i = 0; i < 16; i++) { dk += B[i] * D[i]; B[i] *= kp * (1.f - s); } gk += dk * el * kp * sig(-RK[2 * m + 1]); }
  float* o = G + (size_t)id * 18; for (int i = 0; i < 16; i++) o[i] = g0[i]; o[16] = gr * r * (1.f - r); o[17] = gk;
}
