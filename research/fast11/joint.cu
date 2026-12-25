// What the joined bank is asked, under which stamp a touch is written, and the push on every wire of its five ears (12-25 17:15): the same sums as joined, stamps, joined_back and stamps_back of engine.py, told life by life, so that no big table is ever laid out.
// A block = one life, a thread = one of the 192 cells
// X  M T b 51;  FB  what the fifth ear hears, sf numbers from row to row;  J  M T b sj, from 24 on the two gates and the twelve of content;  wires M 192 x: look 8, near 8, place 3, lamp 2, sound 8, past 17, rest 1;  ear  M 5 16 before the squash;  stil, on5  M
#define NX 51
#define D 8
#define K 3
#define GB 16
#define CB 12
#define PB 192
#define JB 206
#ifndef TK
#define TK 4
#endif
#define F_ __device__ __forceinline__
F_ float sig(float x) { return 1.f / (1.f + expf(-x)); }
F_ float dot(const float* a, const float* b, int n) { float s = 0.f; for (int i = 0; i < n; i++) s += a[i] * b[i]; return s; }
// the sixth ear (12-26 00:20): the echo.  It hears the lamp (a wire for lit, one for dark) and the sound of the look before
struct Cell { const float *wl, *wn, *wm, *ws, *wf, *we; float o5, o0, o1, o2, o3, o4, r, st, tp[K], fp[K];
  F_ Cell(int m, int i, const float* look, const float* near, const float* place, const float* lamp, const float* sound, const float* past, const float* rest, const float* ear, const float* stil, const float* on5, const float* echo, const float* sixth, const float* on6, const float* mind) {
    size_t c = (size_t)m * PB + i; int g = i / CB; wl = look + c * D; wn = near + c * D; wm = lamp + c * 2; ws = sound + c * 8; wf = past + c * 17; we = echo + c * 10; o5 = sig(sixth[(size_t)m * GB + g]) * on6[m]; r = rest[c]; st = stil[m]; const float* e = ear + (size_t)m * 5 * GB + g; o0 = sig(e[0]); o1 = sig(e[GB]); o2 = sig(e[2 * GB]); o3 = sig(e[3 * GB]); o4 = sig(e[4 * GB]) * on5[m]; for (int k = 0; k < K; k++) { tp[k] = tanhf(place[c * K + k]); fp[k] = 1.f + o1 * (tp[k] - 1.f); } } };
struct Heard { float tl[TK], fl[TK], tm, ts, tf, te, fm, fs, ff, fe, base, pr[TK];
  F_ Heard(const Cell& c, const float* x, const float* f, const float* y, float th) {      // th: what the thought itself says to this cell (12-26 01:10)      // y: the look before (none: dark and silent)
    float tn = 0.f; for (int d = 0; d < D; d++) tn += (x[d] + x[D + d] + x[2 * D + d]) * c.wn[d]; tm = tanhf(x[33] * c.wm[0] + (1.f - x[33]) * c.wm[1]); ts = tanhf(dot(x + 24, c.ws, 8)); tf = tanhf(dot(f, c.wf, 17)); fm = 1.f + c.o2 * (tm - 1.f); fs = 1.f + c.o3 * (ts - 1.f); ff = 1.f + c.o4 * (tf - 1.f); te = y ? y[33] * c.we[0] + (1.f - y[33]) * c.we[1] + dot(y + 24, c.we + 2, 8) : c.we[1]; te = tanhf(te + th); fe = 1.f + c.o5 * (te - 1.f); base = fm * fs * ff * fe;
    for (int k = 0; k < K; k++) { float z = tn; for (int d = 0; d < D; d++) z += x[k * D + d] * (c.wl[d] - c.wn[d]); tl[k] = tanhf(z); fl[k] = 1.f + c.o0 * (tl[k] - 1.f); pr[k] = fl[k] * c.fp[k] * base; }
    if (TK == 4) { tl[TK - 1] = tanhf(tn + c.r); fl[TK - 1] = 1.f + c.o0 * (tl[TK - 1] - 1.f); pr[TK - 1] = fl[TK - 1] * base * c.st; } } };
#define EARS const float *look, const float *near, const float *place, const float *lamp, const float *sound, const float *past, const float *rest, const float *ear, const float *stil, const float *on5, const float *echo, const float *sixth, const float *on6, const float *mind
// out: U  M T b TK 192 (what is asked);  O  M T b 206 (the stamp, the gates, the content);  dd  M T b (was anything done)
extern "C" __global__ void joint_fwd(int M, int b, int T, const float* X, const float* FB, int sf, const float* J, int sj, EARS, float* U, float* O, float* dd) {
  __shared__ float SQ[2][TK][PB]; int id = blockIdx.x, i = threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b, g = i / CB * CB; Cell c(m, i, look, near, place, lamp, sound, past, rest, ear, stil, on5, echo, sixth, on6, mind); float was[TK]; for (int k = 0; k < TK; k++) was[k] = 0.f;
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life; const float* x = X + row * NX; Heard h(c, x, FB + row * sf, t ? x - (size_t)b * NX : nullptr, mind[row * PB + i]); auto& S = SQ[t & 1]; for (int k = 0; k < TK; k++) S[k][i] = h.pr[k] * h.pr[k];
    __syncthreads();
    float s = 0.f, any = 0.f; if (t) for (int k = 0; k < TK; k++) { float e = x[42 + k] * (k == K ? c.st : 1.f); s += was[k] * e; any += e; } O[row * JB + i] = s; if (i < JB - PB) O[row * JB + PB + i] = J[row * sj + 24 + i]; if (i == 0) dd[row] = any;
    for (int k = 0; k < TK; k++) { float q = 1e-4f; for (int j = 0; j < CB; j++) q += S[k][g + j]; was[k] = h.pr[k] / sqrtf(q); U[(row * TK + k) * PB + i] = was[k]; }
  }
}
// in: dU  M T b TK 192, dO  M T b 206 (its first 192: the push on the stamp).  out: G  M b 192 51 : look 8, all looks 8, rest 1, place 3, lamp 2, sound 8, past 17 and the dials of the look, the lamp, the sound, the past
extern "C" __global__ void joint_bwd(int M, int b, int T, const float* X, const float* FB, int sf, EARS, const float* dU, const float* dO, float* G, float* dT) {
  __shared__ float SP[TK][PB]; __shared__ float SD[TK][PB]; int id = blockIdx.x, i = threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b, g = i / CB * CB; Cell c(m, i, look, near, place, lamp, sound, past, rest, ear, stil, on5, echo, sixth, on6, mind); float gl[D], gt[D], gs[8], gf[17], gp[K], gm0 = 0.f, gm1 = 0.f, gr = 0.f, e0 = 0.f, e2 = 0.f, e3 = 0.f, e4 = 0.f, e5 = 0.f, ge[10]; for (int j = 0; j < 10; j++) ge[j] = 0.f; for (int d = 0; d < D; d++) gl[d] = gt[d] = gs[d] = 0.f; for (int q = 0; q < 17; q++) gf[q] = 0.f; for (int k = 0; k < K; k++) gp[k] = 0.f;
  for (int t = 0; t < T; t++) {
    size_t row = ((size_t)m * T + t) * b + life; const float *x = X + row * NX, *f = FB + row * sf; const float* pv = t ? x - (size_t)b * NX : nullptr; Heard h(c, x, f, pv, mind[row * PB + i]); for (int k = 0; k < TK; k++) SP[k][i] = h.pr[k] * h.pr[k];
    __syncthreads();
    float n[TK], u[TK], d[TK]; for (int k = 0; k < TK; k++) { float q = 1e-4f; for (int j = 0; j < CB; j++) q += SP[k][g + j]; n[k] = 1.f / sqrtf(q); u[k] = h.pr[k] * n[k]; d[k] = dU[(row * TK + k) * PB + i]; if (t + 1 < T) d[k] += dO[(row + b) * JB + i] * x[(size_t)b * NX + 42 + k] * (k == K ? c.st : 1.f); SD[k][i] = u[k] * d[k]; }
    __syncthreads();
    float db = 0.f, za = 0.f; for (int k = 0; k < TK; k++) { float q = 0.f; for (int j = 0; j < CB; j++) q += SD[k][g + j]; float v = (d[k] - u[k] * q) * n[k], fp = 1.f; if (k == K) v *= c.st; else fp = c.fp[k]; float w = v * h.fl[k], y = v * fp * h.base, z = y * c.o0 * (1.f - h.tl[k] * h.tl[k]); db += w * fp; e0 += y * (h.tl[k] - 1.f); za += z; if (k == K) gr += z; else { gp[k] += w * h.base; for (int j = 0; j < D; j++) gl[j] += z * x[k * D + j]; } }
    for (int j = 0; j < D; j++) gt[j] += za * (x[j] + x[D + j] + x[2 * D + j]);
    float y = db * h.fs * h.ff * h.fe, z = y * c.o2 * (1.f - h.tm * h.tm); e2 += y * (h.tm - 1.f); gm0 += z * x[33]; gm1 += z * (1.f - x[33]); y = db * h.fm * h.ff * h.fe; z = y * c.o3 * (1.f - h.ts * h.ts); e3 += y * (h.ts - 1.f); for (int j = 0; j < 8; j++) gs[j] += z * x[24 + j]; y = db * h.fm * h.fs * h.fe; z = y * c.o4 * (1.f - h.tf * h.tf); e4 += y * (h.tf - 1.f); for (int j = 0; j < 17; j++) gf[j] += z * f[j]; y = db * h.fm * h.fs * h.ff; z = y * c.o5 * (1.f - h.te * h.te); e5 += y * (h.te - 1.f); dT[row * PB + i] = z; if (pv) { ge[0] += z * pv[33]; ge[1] += z * (1.f - pv[33]); for (int j = 0; j < 8; j++) ge[2 + j] += z * pv[24 + j]; } else ge[1] += z;
  }
  float* o = G + ((size_t)id * PB + i) * 62; for (int j = 0; j < D; j++) { o[j] = gl[j]; o[8 + j] = gt[j]; o[22 + j] = gs[j]; } o[16] = gr; for (int k = 0; k < K; k++) o[17 + k] = gp[k]; o[20] = gm0; o[21] = gm1; for (int j = 0; j < 17; j++) o[30 + j] = gf[j]; o[47] = e0; o[48] = e2; o[49] = e3; o[50] = e4; for (int j = 0; j < 10; j++) o[51 + j] = ge[j]; o[61] = e5;
}
