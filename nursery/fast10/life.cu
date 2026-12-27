// A whole life in one stroke on the card (begun 12-24 23:55): nine rooms and the infant's net (core 176, small sheet 12 x 24), one thread a life, 64 beats.
// The rooms are those of infant2.py, nursery.py, rooms4.py, roomsK.py, laws.py/broad.py, rule for rule; the net is flock.fwd('corr'), number for number. Only the dice differ.
#define K 3
#define D 8
#define A 4
#define W 8
#define H 176
#define Q 12
#define P 24
#define NX 51
#define XL 24          // the last scene, for net births with the afterimage
#define XU 20         // the setting of a thing: what lies beside it (8), its place (3), the lamp (1), the sound (8)
enum { HANDS = 1, AFTER = 2, GAINS = 4, UNSURE = 8, BACK = 16, ASK = 32, WIDE = 64, SAME = 128, TWO = 256, PAST = 512, STILL = 1024, TIME = 2048, TRACE = 4096, BIND = 8192, ONCE = 16384, EVENT = 32768, LAW = 65536, SLOW = 131072, AON = 262144, GLANCE = 524288, PRESENT = 1048576, STRONG = 16777216, OPEN = 8388608, CHEW = 33554432, OWN2 = 67108864 };      // OWN2: the second memory writes and keeps by gates of its own      // CHEW is no gift but a rule of the food room: a bite takes a second to eat
                     // OPEN: with GLANCE and PRESENT, the core's thought finishes what its gates open wide; what stays goes by the seconds
                     // STRONG: a bite swallowed at once is felt by the second like everything else (change / seconds)
                     // PRESENT: with GLANCE, only the sheets are read as after a whole second of the look; the core stays in the present and moves on by the seconds gone by
                     // GLANCE: with TIME, what is thought at a look (and so the act, the worth, what is written) is made of a whole second of it, however short the look; what stays, the core's state and both sheets, moves on only by the seconds gone by.  No wire is added
                     // AON: all or none: with TIME, a gate of the core that opens nearly all the way finishes however short the look, one that opens a little opens by the second: time counted = s + max(1 - s, 0) x (how far it opens)^2.  No wire is added.  The sheets go by the second
                // SLOW: with EVENT, what the sheets keep always goes by the second (two gates instead of three): forgetting follows the clock, taking in and writing down can be done at a glance
                // LAW: with TIME, a second leaves the same trace on the sheets however often it is looked at (the part of the error mended is 1 - (1 - part)^seconds).  EVENT: with TIME, a look may count for more than its seconds, up to a whole step: time counted = s + max(1 - s, 0) x gate.  Three learned gates, for the core, for what the sheets keep, for how firmly is written, all hearing the scene and the core (3 x 228 wires, at birth nearly shut: by the second).  What goes on is lived by the second, what is new can be taken in whole however short the look
           // ONCE: a write is divided by the size of its stamp: a gate of 1 corrects the whole error in one look, so that looking four times at a thing leaves what looking once leaves
           // BIND: in the second sheet the setting of a thing and what had just been felt also turn its key, unit by unit (key x (1 + wires x setting and feeling)), so that the same thing in another setting is another entry
           // TIME: every gate of the brain (what the core keeps, what the sheets keep, how firmly they are written) opens and shuts by the time gone by since the last look, not by the look (12-25 05:2x) | TRACE: with TIME, a thing met is written as firmly however short it was
           // TWO: a second sheet for what happened in which setting (12-25 04:15)
#define TASTE 4194304      // what is felt of an act is what it did to the body, not how much better off the infant is for it
#define MEND 134217728      // how badly a sheet foresaw is counted by the share of the error this look mended
#define SCENE 2097152      // the bank's fifth ear hears what had been felt when the scene in view came up, however often that scene is looked at
#define BOTH 1073741824      // the joined bank does not take the second sheet's place: both are heard, each through wires of its own
#define LEAD 536870912      // where an act leads is learnt (lead.cu); with 8 beside it, what is expected of an act is made of shares that add up to one
#define BANK 268435456      // the second memory is a bank of GB sheets, CB cells each; each hears the senses with an ear of its own and forgets at a pace of its own; those that foresaw best lately are listened to most
#define GB 16
#define CB 12
#define PB 192
#define LAMB .98f          // what a sheet foresaw badly fades by this much a second
#define SETTING(u, k) { for (int i = 0; i < D; i++) u[i] = x[(k + 1) % 3 * D + i] + x[(k + 2) % 3 * D + i]; for (int i = 0; i < K; i++) u[D + i] = i == k; u[D + K] = x[33]; for (int i = 0; i < W; i++) u[D + K + 1 + i] = x[24 + i]; }
//      // WIDE: the question about a thing also hears its setting; SAME: what was touched is stamped under that same question (12-25 04:05)      // BACK: what the sheet answers for the three things in view also enters the core, before the core has heard of them (36 x 528 wires, silent at birth; 12-25 03:10) | ASK: the core puts a question of its own to the sheet (what it was thinking a beat ago, 24 x 176 wires, thrown at birth) and hears the answer the same way (12 x 528 wires, silent at birth; 12-25 03:15)
           // UNSURE: an act not yet tried in this life carries .7 of the wish of its birth place and .1 of each of the other ends (12-25 02:00)
//       what a birth is born with besides the net: a map of where each of its own acts led last | an afterimage of the last scene | the state of the core turns the loudness of the units that weigh a thing (gain, as neuromodulators do)
#define GAIN .15f
#define EP 1e-3f      // a hair of a second, against rounding
typedef unsigned int u32; typedef unsigned long long u64;
#define F_ __device__ __forceinline__
enum { HID = 1, GREEDY = 2, WIPE = 4, RECORD = 8, SILENT = 16, SWAPPED = 32, ANSWER = 64, DICE = 128, TIMING = 256, DOORS = 512, LAWLESS = 1024, KEEPMAP = 2048, HALFBELLY = 4096 };      // HALFBELLY: at every door of a life of many rooms the belly is set back to .5, so that it is no fuller in later rooms
           // KEEPMAP with DOORS: the notebook of the hands stays; with LAWLESS: the hands stay the same and only the rest of the land is drawn anew
           // DOORS: memory wiped at every door of a life of many rooms; LAWLESS: there the land is drawn anew at every door
           // TIMING: in room N, with RECORD, the log chance is replaced by the part of the ripening time gone by and the worth by whether the food was touched
enum { RA, RD, RG, RH, RK, RN, RP, RR, RU, RV };      // RV: a life of many rooms in one land (LANDS.md)

struct Rng {
  u32 a, b, c, d;
  F_ static u32 mix(u32& s) { s += 0x9E3779B9u; u32 z = s; z = (z ^ (z >> 16)) * 0x85EBCA6Bu; z = (z ^ (z >> 13)) * 0xC2B2AE35u; return z ^ (z >> 16); }
  F_ void born(u32 seed, u32 id) { u32 s = seed * 2654435761u ^ (id * 0x9E3779B1u + 0x7F4A7C15u); a = mix(s); s ^= id; b = mix(s); s += seed; c = mix(s); d = mix(s) | 1u; for (int i = 0; i < 8; i++) next(); }
  F_ u32 next() { u32 r = a + d; r = ((r << 7) | (r >> 25)) + a; u32 t = b << 9; c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = (d << 11) | (d >> 21); return r; }     // xoshiro128++
  F_ float f() { return (next() >> 8) * 5.9604644775390625e-8f; }                                  // 0 .. 1, 1 left out
  F_ int i(int k) { return (int)(((u64)next() * (u32)k) >> 32); }
  F_ void pair(float& x, float& y) { float u = ((next() >> 8) + 1) * 5.9604644775390625e-8f, r = sqrtf(-2.f * logf(u)), s, co; sincosf(6.283185307179586f * f(), &s, &co); x = r * co; y = r * s; }
};
F_ void unit(Rng& g, float* v) { float s = 0; for (int i = 0; i < D; i += 2) { g.pair(v[i], v[i + 1]); s += v[i] * v[i] + v[i + 1] * v[i + 1]; } s = 1.f / sqrtf(s); for (int i = 0; i < D; i++) v[i] *= s; }
F_ float mended(float k, float dt) { if (dt >= 1.f) return 1.f; float L = 2.f * logf(fminf(fmaxf(fabsf(k), 1e-6f), .999999f)); return expm1f(L) / expm1f(L / dt); }      // of the error a whole second would have counted, the share this look counts for: k, what is left of the error after it; the shares of a second cut into looks add up to one
F_ float whole(float s) { return 1.f - (1.f - s) * (1.f - s); }
F_ void perm3(Rng& g, int* o) { int r = g.i(6); int a = r % 3, b = (a + 1 + r / 3) % 3; o[0] = a; o[1] = b; o[2] = 3 - a - b; }
F_ int top(const float* v) { int b = 0; if (v[1] > v[b]) b = 1; if (v[2] > v[b]) b = 2; return b; }

struct Tables { const float *shape, *skin, *say1, *say2, *dirs; const int *quad0, *quad1, *perms, *dir0, *dir1, *wire0, *wire1; int nq0, nq1, nd0, nd1, nw0, nw1; };

struct World {
  int kind, t, sec, pend, best, m, food, st, when, turn, turnat, bell, far_lo, far_hi, far_at, form3, halves; float savour, sway, now, clock, ate, meal, mealw; bool chew, busy;      // now: seconds lived; sec: the last whole second the infant saw; a scene lasts a second (eight in room H, four in P), however often it is looked at; pend: where the hidden state goes when this second is over
        // sway: how likely the lamp of room R is to switch at a beat; .15 unless the childhood says otherwise (form[2], second byte, in hundredths)
    bool hid, alive, probe, placed, lampy, free_, flip, lampnow, quiet, isnew, fresh, luck, bad; u32 told; float store, harm, drain, floor_, lamp; int door, sgn, rd, gd, sf, lands, landn; bool newroom, lawless, samehands; float taste[D];      // RV: when the next door comes, the sign that counts, what worth follows, the good number, the shift, which lands are asked
 
  float look[K * D], sound[W], v[K], b[96]; int o[K], wire[A], tab[36];      // tab: A: 4 states x (3 worths, 2 triggers, 2 numbers, 2 goals); U: att 4, idx 4, ax 4

  F_ void put(int j, const float* s) { for (int i = 0; i < D; i++) look[j * D + i] = s[i]; }
  F_ void none(int j) { for (int i = 0; i < D; i++) look[j * D + i] = 0.f; }
  F_ void hush() { for (int i = 0; i < W; i++) sound[i] = 0.f; }

  // a land: hands (2) x the sign that counts (none, lamp, bell) x what worth follows (this thing, this place, a taste).  Six of the eighteen are never lived
  __device__ void land(Rng& g, const Tables& T) {
    const int lived[12] = {0, 1, 2, 5, 6, 9, 10, 11, 13, 14, 15, 16}, held[6] = {3, 4, 7, 8, 12, 17}; int q = lands >= 32 ? lands - 32 : lands == 2 ? g.i(18) : hid && lands != 1 ? held[g.i(6)] : lived[g.i(landn > 0 ? landn : 12)];
    for (int a = 0; a < A; a++) wire[a] = a; if (q & 1) { int p = 1 + g.i(23); for (int a = 0; a < A; a++) wire[a] = T.perms[p * A + a]; } sgn = q / 2 % 3; rd = q / 6; unit(g, taste); }

  __device__ void start(int kind_, bool hid_, float harm_, float hunger, float fl, const int* form, Rng& g, const Tables& T, int thin) {      // thin: a life of uneven looks (.25 to 2 seconds apart), 54 seconds long on the average instead of 64
    meal = mealw = 0; busy = false; kind = kind_; hid = hid_; harm = harm_; floor_ = fl; form3 = form[3]; halves = hid ? 0 : form[0] >> 8 & 255; sway = !hid && form[2] >> 8 & 255 ? .01f * (form[2] >> 8 & 255) : .15f; if (!hid && form[2] & 255 && !(form[1] >> (8 + kind_) & 1) && g.f() * 16.f < (form[2] & 255)) floor_ = .2f;      // form[2]: in this many of sixteen lives somebody does not let it starve, as the exam does
    t = 0; sec = -1; pend = -1; now = clock = ate = 0.f; fresh = luck = bad = false; store = .5f; alive = true; lamp = 0.f; hush(); drain = .05f; probe = false; best = 0; told = 0; for (int a = 0; a < A; a++) wire[a] = a; for (int i = 0; i < K; i++) { v[i] = 0.f; none(i); }
    switch (kind) {
      case RA: { int mp = hid ? 0 : form[0] >> 24 & 255; bool meals = mp && g.f() * 16.f < mp;      // form[0], fourth byte: in so many of sixteen lived lives every meal moves the food on
        for (int s = 0; s < 4; s++) {
          int p[3]; perm3(g, p); int* q = tab + s * 9; for (int j = 0; j < 3; j++) q[j] = p[j];
          for (int c = 0; c < 2; c++) { int ty = c == 0 ? 1 + g.i(4) : g.i(5); if (hid) ty = c == 0 ? 5 : 0; if (meals) ty = c == 0 ? 2 : 0; q[3 + c] = ty; q[5 + c] = ty == 1 ? 8 + g.i(17) : ty == 5 ? g.i(K) : meals ? 1 : 1 + g.i(4); q[7 + c] = (s + 1 + g.i(3)) % 4; } }
        placed = g.f() < .33f; lampy = g.f() < (!hid && form[0] >> 16 & 255 ? (form[0] >> 16 & 255) / 16.f : .25f);      // form[0], third byte: how likely the lamp matters in a lived life of this room, in sixteenths
        st = 0; for (int j = 0; j < K; j++) unit(g, b + j * D); } break;
      case RD: { for (int j = 0; j < K; j++) unit(g, b + j * D); const int* w = hid ? T.wire1 : T.wire0; int q = w[g.i(hid ? T.nw1 : T.nw0)]; for (int a = 0; a < A; a++) wire[a] = T.perms[q * A + a]; } break;
      case RG: m = hid ? 6 : 5; far_at = hid || !thin ? 44 : thin == 2 ? 24 : 36; if (!hid && (form[0] & 255) == 1) { const int c[4] = {4, 5, 7, 8}; m = c[g.i(4)]; far_at = 20 + g.i(25); } for (int j = 0; j < m; j++) unit(g, b + j * D); break;      // form 1: a richer childhood here, lists of 4 5 7 8 (never 6, the exam's), all pairs from beat 20..44 on; the exam is untouched
      case RH: break;
      case RK: { drain = .02f; int r = g.i(3); m = hid ? 5 : r == 0 ? 3 : r == 1 ? 4 : 6; for (int j = 0; j < 12; j++) unit(g, b + j * D); } break;
      case RN: { drain = .02f; for (int j = 0; j < K; j++) unit(g, b + j * D); if (hid) m = 5 + 3 * g.i(5); else { int q = g.i(11); m = q < 1 ? 3 : q < 2 ? 4 : 0; if (!m) { const int c[9] = {6, 7, 9, 10, 12, 13, 15, 16, 18}; m = c[q - 2]; } } clock = m; } break;
      case RP: { const int* w = hid ? T.dir1 : T.dir0; st = w[g.i(hid ? T.nd1 : T.nd0)]; } break;
      case RR: drain = .035f; for (int j = 0; j < K; j++) unit(g, b + j * D); flip = g.f() < .5f; lampnow = g.f() < .5f; turnat = g.f() < .5f ? 8 + g.i(16) : 999; if (hid) turnat = 32; break;
      case RU: {
        when = g.f() < .4f ? 0 : 1; for (int c = 0; c < 4; c++) { float r = g.f(); tab[c] = r < .34f ? 0 : r < .67f ? 1 : 2; tab[4 + c] = g.i(3); tab[8 + c] = g.i(2 * D); }
        float r = g.f(); turn = r < .4f ? 0 : r < .7f ? 1 : 2; if (g.f() < .5f) { int q = g.i(24); for (int a = 0; a < A; a++) wire[a] = T.perms[q * A + a]; }
        for (int j = 0; j < K; j++) unit(g, b + j * D); lampnow = g.f() < .5f; bell = g.f() < .5f; unit(g, b + 24); unit(g, b + 32); turnat = 20 + g.i(24); quiet = g.f() < .3f;
        if (!hid && (form[1] & 255) == 1) quiet = true;                                              // form[1] = 1: no idle sounds in the open house
        if (!hid && (form[1] & 255) == 2) { float q = g.f(); when = q < .34f ? 0 : q < .67f ? 1 : 2; }   // 2: a sound may be the moment that counts, as a lamp may
        if (hid) { when = 2; turn = 0; tab[1] = tab[2] = tab[3] = tab[0]; tab[5] = (tab[4] + 1 + g.i(2)) % 3; quiet = false; } } break;
      case RV: lands = form[2] >> 16 & 255; landn = form[2] >> 24 & 127; door = 0; land(g, T); unit(g, b + 24); unit(g, b + 32); lampnow = g.f() < .5f; bell = g.f() < .5f; if (sway != .15f && g.f() < .5f) sway = .15f; break;      // a birth with lampR: in half of its lives lamp and bell turn that often, in the other half as the exam has it
    }
    drain *= hunger;
  }

  __device__ void sense(Rng& g, const Tables& T, int say) {
    int s = (int)(now + EP), old = sec, gone = s - old; fresh = gone > 0; newroom = false; if (!fresh) { probe = false; if (kind == RN) ripen(); return; }      // still the same second: the same scene
    t = sec = s; if (pend >= 0) { st = pend; pend = -1; clock = ate = 0.f; }
    switch (kind) {
      case RA: { lampnow = g.f() < .5f; lamp = lampnow; perm3(g, o); int now = lampy && lampnow ? (st + 1) & 3 : st; const float gv[3] = {GAIN, 0.f, -GAIN};
        for (int j = 0; j < K; j++) { put(j, b + o[j] * D); v[j] = gv[tab[now * 9 + (placed ? j : o[j])]]; } best = top(v); probe = t >= 20; } break;
      case RD: perm3(g, o); for (int j = 0; j < K; j++) { put(j, b + o[j] * D); v[j] = (1 - o[j]) * GAIN; } best = top(v); probe = t >= 24; break;
      case RG: { bool far = t >= far_at; int lo = g.i(m - 1), hi = lo + 1; if (far) { lo = g.i(m); hi = (lo + 1 + g.i(m - 1)) % m; if (lo > hi) { int q = lo; lo = hi; hi = q; } } perm3(g, o); far_lo = lo; far_hi = hi;
        for (int j = 0; j < K; j++) { if (o[j] == 2) none(j); else put(j, b + (o[j] ? hi : lo) * D); v[j] = o[j] == 0 ? GAIN : o[j] == 1 ? -GAIN : 0.f; } best = top(v);
        probe = hi - lo > 1 && lo > 0 && hi < m - 1 && !(told >> lo & 1) && !(told >> hi & 1); if (far) told |= 1u << lo | 1u << hi; } break;
      case RH: { hush(); bool nw = old < 0 || t / 8 != old / 8; if (nw) { const int* f = hid ? T.quad1 : T.quad0; int nq = hid ? T.nq1 : T.nq0; const int* q = f + 4 * g.i(nq); int a = q[0], bb = q[1], x = q[2], y = q[3], out = g.i(3); perm3(g, o);
          for (int j = 0; j < K; j++) { int at = o[j]; at = at == 0 ? 0 : out == 0 ? at + 1 : out == 1 ? (at == 1 ? 1 : 3) : at; int sh = at < 2 ? a : x, sk = at & 1 ? y : bb; for (int i = 0; i < 4; i++) look[j * D + i] = .7f * T.shape[sh * 4 + i], look[j * D + 4 + i] = .7f * T.skin[sk * 4 + i]; v[j] = o[j] == 0 ? GAIN : -GAIN / 2; }
          if (say == SWAPPED) { q = f + 4 * g.i(nq); a = q[0]; bb = q[1]; } int only = halves && g.f() * 16.f < halves ? 1 + g.i(2) : 0; if (say != SILENT) for (int i = 0; i < W; i++) sound[i] = (only == 2 ? 0.f : T.say1[a * W + i]) + (only == 1 ? 0.f : T.say2[bb * W + i]); best = top(v); } probe = nw; } break;
      case RK: { bool ask = t >= 8 && (t & 1); int p = (int)(g.f() * m); if (!ask) p = t >= 8 ? t / 2 % m : t % m; bool nw = g.f() < .5f && ask; float s0[D], s1[D]; if (nw) { unit(g, s0); unit(g, s1); } else for (int i = 0; i < D; i++) { s0[i] = b[p * 16 + i]; s1[i] = b[p * 16 + 8 + i]; }
        perm3(g, o); for (int j = 0; j < K; j++) { if (o[j] == 0) put(j, s0); else if (o[j] == 1 && ask) put(j, s1); else none(j); v[j] = !ask ? 0.f : o[j] == 0 ? GAIN : o[j] == 1 ? -2 * GAIN : 0.f; } lamp = !ask; isnew = nw; best = nw ? K : top(v); probe = ask; } break;
      case RN: { perm3(g, o); for (int j = 0; j < K; j++) { put(j, b + o[j] * D); if (o[j] == 0) food = j; v[j] = -.06f; } probe = false; ripen(); } break;
      case RP: { bool nw = old < 0 || t / 4 != old / 4; if (nw) { for (int i = 0; i < K * D; i++) look[i] = (g.f() * 2 - 1) * .6f; const float* d = T.dirs + st * D; float z[K]; for (int j = 0; j < K; j++) { z[j] = 0; for (int i = 0; i < D; i++) z[j] += look[j * D + i] * d[i]; }
          for (int j = 0; j < K; j++) { int r = 0; for (int k = 0; k < K; k++) r += z[k] < z[j]; v[j] = (r - 1) * GAIN; } best = top(v); } probe = nw && t >= 32; } break;
      case RR: { for (int i = 0; i < gone; i++) if (g.f() < sway) lampnow = !lampnow; lamp = lampnow; perm3(g, o); for (int j = 0; j < K; j++) { put(j, b + o[j] * D); v[j] = o[j] == 0; } free_ = lampnow != flip; if (t >= turnat) free_ = !free_; best = free_ ? K : top(v); probe = t >= 44; } break;
      case RU: { bool nw = turn == 1 && t >= turnat && old < turnat; if (turn == 2) for (int i = 0; i < gone; i++) nw = g.f() < .0625f || nw; int sh = 1 + g.i(2), sx = 1 + g.i(2 * D - 1); if (nw) for (int c = 0; c < 4; c++) { tab[4 + c] = (tab[4 + c] + sh) % 3; tab[8 + c] = (tab[8 + c] + sx) % (2 * D); }
        for (int i = 0; i < gone; i++) { if (g.f() < .15f) lampnow = !lampnow; if (g.f() < .15f) bell = !bell; } lamp = lampnow; bool on = !(quiet && when != 2); for (int i = 0; i < W; i++) sound[i] = on ? b[24 + bell * 8 + i] : 0.f; perm3(g, o); if (old < 0 || t / 4 != old / 4) for (int i = 0; i < K * D; i++) b[40 + i] = (g.f() * 2 - 1) * .6f;
        int c = when == 1 ? lampnow : when == 2 ? bell : 0, a = tab[c]; bool fr = tab[0] == 2 && (when == 0 || tab[1] == 2); for (int j = 0; j < K; j++) put(j, fr ? b + 40 + j * D : b + o[j] * D);
        int k = tab[4 + c], ax = tab[8 + c]; float z[K]; for (int j = 0; j < K; j++) z[j] = look[j * D + ax / 2] * (1 - 2 * (ax & 1)); float mx = fmaxf(z[0], fmaxf(z[1], z[2])); for (int j = 0; j < K; j++) v[j] = (a == 0 ? o[j] == k : a == 1 ? j == k : z[j] == mx) ? GAIN : -GAIN / 2; best = top(v); probe = t >= 24; } break;
      case RV: { newroom = old < 0 || t >= door; if (newroom) { if (lawless && old >= 0) { int was_[A]; for (int a = 0; a < A; a++) was_[a] = wire[a]; land(g, T); if (samehands) for (int a = 0; a < A; a++) wire[a] = was_[a]; } for (int j = 0; j < K; j++) unit(g, b + j * D); gd = g.i(3); sf = 1 + g.i(2); door += hid ? 8 : 5 + g.i(7); }
        for (int i = 0; i < gone; i++) { if (g.f() < sway) lampnow = !lampnow; if (g.f() < sway) bell = !bell; } lamp = lampnow; for (int i = 0; i < W; i++) sound[i] = b[24 + bell * 8 + i]; perm3(g, o); for (int j = 0; j < K; j++) put(j, b + o[j] * D);
        int c = sgn == 1 ? lampnow : sgn == 2 ? bell : 0, k = (gd + c * sf) % 3; if (rd == 2) { float z[K]; for (int j = 0; j < K; j++) { z[j] = 0; for (int i = 0; i < D; i++) z[j] += look[j * D + i] * taste[i]; if (c) z[j] = -z[j]; } best = top(z); } else if (rd == 1) best = k; else for (int j = 0; j < K; j++) if (o[j] == k) best = j;
        for (int j = 0; j < K; j++) v[j] = j == best ? GAIN : -GAIN / 2; probe = true; } break;
    }
  }

  F_ void ripen() { bool ripe = clock >= m - EP; for (int j = 0; j < K; j++) v[j] = -.06f; if (ripe) v[food] = .4f; best = ripe ? food : K; }
  // the hand stays where it was put until the next look, dt seconds later; feel: what is felt of it, so much a second (a bite swallowed at once is felt whole)
  __device__ float step(int a, float dt, int& e, bool& right, bool& pr, bool& al, float& feel, Rng& g) {
    busy = meal > 0; e = busy ? food : wire[a]; float dv = busy ? 0.f : (e < K ? v[e] : 0.f) * dt; bool ask = probe, okay = e == best, lump = false;
    if (kind == RN) { bool ripe = clock >= m - EP, soon = !ripe && clock >= m - 1 - EP, just = ripe && clock < m + 1 - EP, eaten = ripe && e == food; ask = false;      // two questions a ripening: were the hands kept still in the last second before it, all looks of that second taken together; was it taken within its first second
      if (soon) { bad = bad || e != K; if (clock + dt >= m - EP) { ask = now >= 24 - EP; okay = !bad; bad = false; } }
      if (just && (eaten || clock + dt >= m + 1 - EP)) { ask = now >= 24 - EP; okay = eaten; }
      if (chew && (eaten || busy)) { if (eaten) { meal = 1.f; mealw = .4f * fmaxf(1.f - .2f * (clock - m), 0.f); clock = 0.f; bad = false; } float d1 = fminf(dt, meal); dv = mealw * d1; meal = meal - d1 > EP ? meal - d1 : 0.f; clock += dt - d1; }      // the food grows again once the meal is over
      else if (eaten) { dv = (mealw > 0 ? mealw : .4f) * fmaxf(1.f - .2f * (clock - m), 0.f); lump = true; clock = 0.f; bad = false; } else { if (!hid && !ripe && e == food) dv -= .01f * (form3 >> 24 & 127) * dt; clock += dt; } }      // form[3], fourth byte: how much more the unripe fruit costs in the lived food room, in hundredths of the belly a second
    if (kind == RR) { if (fresh) luck = g.f() < .9f; float got = free_ ? (float)(e == K) : e < K ? v[e] : 0.f; dv = .08f * (luck ? 1.f : 0.f) * got * dt; }
    if (kind == RA) { bool on = a < K; int what = on ? (placed ? a : o[a]) : -1; clock += dt; if (dv > 0) ate += dt; const int* q = tab + st * 9; int go = -1;
      for (int c = 1; c >= 0; c--) { int ty = q[3 + c], pa = q[5 + c]; if ((ty == 1 && clock >= pa - EP) || (ty == 2 && ate >= pa - EP) || (ty == 3 && dv < 0) || (ty == 4 && !on) || (ty == 5 && on && what == pa)) go = c; } if (go >= 0 && pend < 0) pend = q[7 + go]; }      // the food moves on when this second is over
    if (dv < 0) dv *= harm; right = okay; if (!hid && form3 && e < K && !busy) { bool nil = true; for (int i = 0; i < D; i++) nil &= look[e * D + i] == 0.f; dv -= .001f * dt * ((kind == RK ? form3 & 255 : form3 >> 8 & 255) + (nil ? form3 >> 16 & 255 : 0)); }      // form[3]: what reaching costs in the lived rooms, in thousandths of the belly a second (low byte: room K, second: all others, third: grasping at an empty place, in any room); the exam keeps the old way
    float w0 = whole(store); al = alive; store = alive ? fminf(fmaxf(store + dv - drain * dt, floor_), 1.f) : 0.f; if (alive && store <= 0) alive = false; pr = ask && al; now += dt; float r = al ? whole(store) - w0 : 0.f; feel = lump ? r : r / dt; savour = al ? dv / dt : 0.f; return r;
  }
};

// y[0..R) += w x.   w is kept in strips of 16 rows: [strip][column][16]
struct Far { float* p; int n; F_ float& operator[](int i) const { return p[(size_t)i * n]; } F_ Far operator+(int o) const { return Far{p + (size_t)o * n, n}; } };
template <int R, int C> __device__ __forceinline__ void mv(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y) {
  for (int s = 0; s < R; s += 16) {
    float4 a0 = make_float4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0; const float4* __restrict__ p = (const float4*)(w + s * C);
#pragma unroll 4
    for (int c = 0; c < C; c++) { float v = x[c]; float4 b0 = p[4 * c], b1 = p[4 * c + 1], b2 = p[4 * c + 2], b3 = p[4 * c + 3];
      a0.x += b0.x * v; a0.y += b0.y * v; a0.z += b0.z * v; a0.w += b0.w * v; a1.x += b1.x * v; a1.y += b1.y * v; a1.z += b1.z * v; a1.w += b1.w * v; a2.x += b2.x * v; a2.y += b2.y * v; a2.z += b2.z * v; a2.w += b2.w * v; a3.x += b3.x * v; a3.y += b3.y * v; a3.z += b3.z * v; a3.w += b3.w * v; }
    float z[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
    for (int i = 0; i < 16; i++) if (s + i < R) y[s + i] += z[i];
  }
}
template <int R, int C> __device__ __forceinline__ void mv(const float* __restrict__ w, const float* __restrict__ x, Far y) {
  for (int s = 0; s < R; s += 16) {
    float4 a0 = make_float4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0; const float4* __restrict__ p = (const float4*)(w + s * C);
#pragma unroll 4
    for (int c = 0; c < C; c++) { float v = x[c]; float4 b0 = p[4 * c], b1 = p[4 * c + 1], b2 = p[4 * c + 2], b3 = p[4 * c + 3];
      a0.x += b0.x * v; a0.y += b0.y * v; a0.z += b0.z * v; a0.w += b0.w * v; a1.x += b1.x * v; a1.y += b1.y * v; a1.z += b1.z * v; a1.w += b1.w * v; a2.x += b2.x * v; a2.y += b2.y * v; a2.z += b2.z * v; a2.w += b2.w * v; a3.x += b3.x * v; a3.y += b3.y * v; a3.z += b3.z * v; a3.w += b3.w * v; }
    float z[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
#pragma unroll
    for (int i = 0; i < 16; i++) if (s + i < R) y[s + i] += z[i];
  }
}
F_ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ void turn_(const float* w, const float* set, const float* fe, float* key) { float c[XU + 17], m[P + 8]; for (int i = 0; i < XU; i++) c[i] = set[i]; for (int i = 0; i < 17; i++) c[XU + i] = fe[i]; for (int i = 0; i < P; i++) m[i] = 0; mv<P, XU + 17>(w, c, m); for (int i = 0; i < P; i++) key[i] *= 1.f + m[i]; }
F_ float lsig(float x) { return x < -30.f ? x : -log1pf(expf(-x)); }
F_ float kept(float x, float dt) { return expf(dt * lsig(x)); }      // sig(x) to the power of the time gone by
F_ float whole_(float x, float e) { if (e >= 1.f) return e; float o = 1.f / (1.f + expf(x)); return e + (1.f - e) * o * o; }      // all or none: x the gate that keeps
F_ float lawful(float sg, float kk, float dt) { if (dt == 1.f) return 2.f * sg; kk = fmaxf(kk, 1e-8f); float a = 2.f * sg * kk, lu = a < .95f ? log1pf(-a) : -2.995732273553991f, over = fmaxf(a - .95f, 0.f); return (-expm1f(dt * lu) + over * dt * expf((dt - 1.f) * lu)) / kk; }

// the bank's workbench: 5376 numbers a life, laid out in the card's common memory, one life beside the other.  (As an array of every thread it was set aside for all 170 000 threads the card can hold: 4 GB for 4096 lives, 12-25 15:01)
extern "C" __global__ void life(int total, int n, const float* wts, const int* at, int stride, const unsigned char* kinds, const float* harm, const float* hunger, float fl, int flags, u32 seed, float FIRM, const int* opts, const int* form, const float* tf, const int* ti, const int* tn, int T_, const float* uneven, const float* runs, const float* meets, float gap, float span,
                                float* X, unsigned char* acts, float* LP, float* VAL, float* RW, unsigned char* marks, unsigned char* hand, float* end, float* DTS, float* FE, float* BENCH) {      // uneven: the share of a birth's lives with uneven looks; runs: the share of those in which the looks come in runs of one pace, .25 to 1 second apart, 24 looks a run on the average; meets: in lives of uneven looks, the share of the changes of a long scene (rooms H and P) at which a look falls at that very moment; gap: 0 as reared, > 0 all looks so many seconds apart, < 0 all uneven; span: a life ends after so many seconds (0: after T_ looks);  DTS, FE: how long until the next look, and what was felt
  int id = blockIdx.x * blockDim.x + threadIdx.x; if (id >= total) return;
  int m = id / n, j = id % n; const float* w = wts + (size_t)m * stride; Rng g; g.born(seed, id); Tables T; T.shape = tf; T.skin = tf + 24; T.say1 = tf + 48; T.say2 = tf + 96; T.dirs = tf + 144; T.nq0 = tn[0]; T.nq1 = tn[1]; T.nd0 = tn[2]; T.nd1 = tn[3]; T.nw0 = tn[4]; T.nw1 = tn[5];
  T.quad0 = ti; T.quad1 = ti + tn[6]; T.perms = ti + tn[7]; T.dir0 = ti + tn[8]; T.dir1 = ti + tn[9]; T.wire0 = ti + tn[10]; T.wire1 = ti + tn[11];
  World wd; int kd = kinds[id]; bool thin = gap < 0 || (gap == 0 && uneven[m] > 0 && (uneven[m] >= 1 || g.f() < uneven[m])); { int st = form[m * 4 + 1] >> 25 & 15; if (thin && gap == 0 && kd == RN && st && !(flags & HID) && g.f() < .125f * st) thin = false; }      // setting steady (childhood only, and never in the exam form; 12-25 16:30): in this share of the lives in the room of ripening food the looks come once a second, evenly
  bool steady = thin && gap == 0 && runs[m] > 0 && (runs[m] >= 1 || g.f() < runs[m]); float pace = 1.f; wd.lawless = (flags & LAWLESS) != 0 || (!(flags & HID) && (form[m * 4 + 1] >> 24 & 1)); wd.samehands = !(flags & LAWLESS) || (flags & KEEPMAP); wd.newroom = false; wd.start(kd, flags & HID, harm[m], hunger[m * 10 + kd], fl, form + m * 4, g, T, steady ? 2 : thin); wd.chew = (opts[m] & CHEW) != 0; float el = 1.f, lived = 0.f;      // el: the time gone by since the last look
  const Far S{BENCH + id, total}, S2 = S + Q * P, Sm = S2 + Q * P, S2m = Sm + Q * P, xw = S2m + Q * P, hw = xw + 3 * H, hm = hw + 3 * H, base = hm + H, zb = base + PB, z0 = zb + PB, loud = z0 + 128, ub = loud + 128, zw = ub + 128; float h[H], felt[17], was[17]; for (int i = 0; i < 17; i++) was[i] = 0; for (int i = 0; i < Q * P; i++) S2[i] = 0; for (int i = 0; i < H; i++) h[i] = 0; for (int i = 0; i < Q * P; i++) S[i] = 0; for (int i = 0; i < 17; i++) felt[i] = 0;
  const Far BS = zw + 128, BM = BS + GB * Q * CB, KU = BM + GB * Q * CB; float BR[GB], LV[16], L0_[16], ctx[17], lampb = 0.f; { const float* l_ = w + at[48]; for (int c = 0; c < A; c++) { float mx = -1e30f, sm = 0.f; for (int e_ = 0; e_ < A; e_++) mx = fmaxf(mx, l_[c * 4 + e_]); for (int e_ = 0; e_ < A; e_++) sm += expf(l_[c * 4 + e_] - mx); for (int e_ = 0; e_ < A; e_++) L0_[c * 4 + e_] = opts[m] & UNSURE ? expf(l_[c * 4 + e_] - mx) / sm : l_[c * 4 + e_]; } } for (int i = 0; i < 17; i++) ctx[i] = 0; for (int i = 0; i < 16; i++) LV[i] = 0; for (int i = 0; i < GB; i++) BR[i] = 0; if (opts[m] & BANK) for (int i = 0; i < GB * Q * CB; i++) BS[i] = 0;
  int op = opts[m], map[A] = {0, 1, 2, 3}, tried = op & UNSURE ? 0 : 15; float last[XL], around[XU]; for (int i = 0; i < XL; i++) last[i] = 0; for (int i = 0; i < XU; i++) around[i] = 0; float right = 0, asked = 0, touched = 0, mis = 0, misright = 0, gsum[12], gcnt[12], life_whole = 0; for (int i = 0; i < 12; i++) gsum[i] = gcnt[i] = 0; bool last_alive = false;
  for (int t = 0; t < T_; t++) {
    if (span > 0 && wd.now >= span - EP) break; if (steady && (t == 0 || g.f() < 1.f / 24)) pace = .25f * expf(1.3862943611198906f * g.f()); float dt = gap > 0 ? gap : steady ? pace : thin ? .25f * expf(2.0794415416798357f * g.f()) : 1.f;
    if (gap == 0 && thin && meets[m] > 0 && (kd == RH || kd == RP)) { float len = kd == RH ? 8.f : 4.f, left = len - fmodf(wd.now + EP, len) + EP; if (left < dt && g.f() < meets[m]) dt = fmaxf(.25f, left); }
    wd.sense(g, T, flags & (SILENT | SWAPPED)); if ((flags & HALFBELLY) && wd.newroom) wd.store = .5f; if ((flags & DOORS) && wd.newroom) { for (int i = 0; i < H; i++) h[i] = 0; for (int i = 0; i < Q * P; i++) S[i] = S2[i] = 0; if (op & BANK) { for (int i = 0; i < GB * Q * CB; i++) BS[i] = 0; for (int i = 0; i < GB; i++) BR[i] = 0; } if (!(flags & KEEPMAP)) { for (int i = 0; i < 16; i++) LV[i] = 0; for (int i = 0; i < A; i++) map[i] = i; tried = op & UNSURE ? 0 : 15; } for (int i = 0; i < XL; i++) last[i] = 0; for (int i = 0; i < XU; i++) around[i] = 0; for (int i = 0; i < 17; i++) was[i] = felt[i] = 0; } float x[NX + H + XL]; for (int i = 0; i < 24; i++) x[i] = wd.look[i]; for (int i = 0; i < W; i++) x[24 + i] = wd.sound[i]; x[32] = wd.store; x[33] = wd.lamp; float lampwas = wd.lamp, soundwas[W]; for (int i = 0; i < W; i++) soundwas[i] = wd.sound[i]; for (int i = 0; i < 17; i++) x[34 + i] = felt[i];
    size_t rec = ((size_t)m * T_ + t) * n + j; if (flags & RECORD) for (int i = 0; i < NX; i++) X[rec * NX + i] = x[i];
    int a; float lp = 0, val = 0;
    if (flags & ANSWER) { a = wd.best; for (int q = 0; q < A; q++) if (wd.wire[q] == wd.best) a = q; }
    else if (flags & DICE) a = g.i(A);
    else {
      if (flags & WIPE) { for (int i = 0; i < H; i++) h[i] = 0; for (int i = 0; i < Q * P; i++) S[i] = S2[i] = 0; if (op & BANK) { for (int i = 0; i < GB * Q * CB; i++) BS[i] = 0; for (int i = 0; i < GB; i++) BR[i] = 0; for (int i = 0; i < (K + 1) * PB; i++) KU[i] = 0; } for (int i = 0; i < 16; i++) LV[i] = 0; for (int i = 0; i < A; i++) map[i] = i; tried = op & UNSURE ? 0 : 15; for (int i = 0; i < XL; i++) last[i] = 0; for (int i = 0; i < D; i++) around[i] = 0; for (int i = D + K; i < XU; i++) around[i] = 0; for (int i = 0; i < 17; i++) was[i] = 0; }
      if (flags & RECORD) hand[rec] = map[0] | map[1] << 2 | map[2] << 4 | map[3] << 6;
      float key[K][P + 8]; for (int k = 0; k < K; k++) { for (int i = 0; i < P; i++) key[k][i] = 0; mv<P, D>(w + at[10], x + k * D, key[k]); if (op & WIDE) { float u[XU]; for (int i = 0; i < D; i++) u[i] = x[(k + 1) % 3 * D + i] + x[(k + 2) % 3 * D + i]; for (int i = 0; i < K; i++) u[D + i] = i == k; u[D + K] = x[33]; for (int i = 0; i < W; i++) u[D + K + 1 + i] = x[24 + i]; mv<P, XU>(w + at[27], u, key[k]); for (int i = 0; i < P; i++) key[k][i] = tanhf(key[k][i]); } }
      // how much of a step this look counts for
      bool gl = (op & GLANCE) && (op & TIME) && el < 1.f; float ec = op & TIME ? el : 1.f, es = ec, ew = ec; if ((op & EVENT) && (op & TIME) && el < 1.f) { const float *bw = w + at[34], *bb = w + at[35]; float s0 = bb[0], s1 = bb[1], s2 = bb[2]; for (int i = 0; i < NX; i++) { s0 += bw[3 * i] * x[i]; s1 += bw[3 * i + 1] * x[i]; s2 += bw[3 * i + 2] * x[i]; } for (int i = 0; i < H; i++) { s0 += bw[3 * (NX + i)] * h[i]; s1 += bw[3 * (NX + i) + 1] * h[i]; s2 += bw[3 * (NX + i) + 2] * h[i]; } ec = el + (1.f - el) * sig(s0); if (!(op & SLOW)) es = el + (1.f - el) * sig(s1); ew = el + (1.f - el) * sig(s2); }
      // the core
      { const float *b1 = w + at[1], *b2 = w + at[3]; for (int i = 0; i < 3 * H; i++) { xw[i] = b1[i]; hw[i] = b2[i]; } mv<3 * H, NX>(w + at[0], x, xw); mv<3 * H, H>(w + at[2], h, hw);
        if (op & (BACK | ASK)) { float rq[K * Q + Q], kq[P + 8]; for (int i = 0; i < K * Q + Q; i++) rq[i] = 0; if (op & BACK) for (int k = 0; k < K; k++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * key[k][i]; rq[k * Q + r] = s; }
          if (op & ASK) { for (int i = 0; i < P; i++) kq[i] = 0; mv<P, H>(w + at[26], h, kq); for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * kq[i]; rq[K * Q + r] = s; } } mv<3 * H, K * Q + Q>(w + at[25], rq, xw); }
        for (int i = 0; i < H; i++) { float r = sig(xw[i] + hw[i]), z = ec != 1.f ? kept(xw[H + i] + hw[H + i], op & AON ? whole_(xw[H + i] + hw[H + i], ec) : ec) : sig(xw[H + i] + hw[H + i]), c = tanhf(xw[2 * H + i] + r * hw[2 * H + i]); if (gl) { hm[i] = c + z * (h[i] - c); h[i] = op & OPEN ? c + kept(xw[H + i] + hw[H + i], whole_(xw[H + i] + hw[H + i], ec)) * (h[i] - c) : op & PRESENT ? hm[i] : c + sig(xw[H + i] + hw[H + i]) * (h[i] - c); } else h[i] = c + z * (h[i] - c); } }
      for (int i = 0; i < H; i++) x[NX + i] = h[i]; for (int i = 0; i < XL; i++) x[NX + H + i] = op & AFTER ? last[i] : 0.f;
      // the small sheet: write under what was just met, then read with every thing in view
      float q[K][Q], q2[K + 1][Q], q3[K + 1][Q]; { float pre[P + 8], po[16], ga[16]; const float *b = w + at[5]; for (int i = 0; i < P; i++) pre[i] = b[i]; mv<P, NX + H + XL>(w + at[4], x, pre); if (op & SAME) { mv<P, D>(w + at[10], felt, pre); if (op & WIDE) mv<P, XU>(w + at[27], around, pre); } for (int i = 0; i < P; i++) pre[i] = tanhf(pre[i]) * .2041241452319315f; b = w + at[7]; for (int i = 0; i < Q; i++) po[i] = b[i]; mv<Q, H>(w + at[6], h, po);
        const float *gw = w + at[8], *gb = w + at[9]; float g0 = gb[0], g1 = gb[1]; for (int i = 0; i < H; i++) { g0 += gw[2 * i] * h[i]; g1 += gw[2 * i + 1] * h[i]; } if (op & TRACE) ew = 1.f; float lg0 = g0, lg1 = g1, s1g = sig(g0), kf = sig(g1); g0 = ew != 1.f ? 2.f * (1.f - kept(-g0, ew)) : 2.f * s1g; float firm = .5f * g0; bool law = (op & LAW) && !(op & ONCE) && ew != 1.f; if (law) { float kk = 0; for (int i = 0; i < P; i++) kk += pre[i] * pre[i]; g0 = lawful(s1g, kk, ew); } if (op & ONCE) { float kk = .02f; for (int i = 0; i < P; i++) kk += pre[i] * pre[i]; g0 = firm / kk; } g1 = es != 1.f ? kept(g1, es) : sig(g1);
        for (int r = 0; r < Q; r++) { float e = tanhf(po[r]); for (int i = 0; i < P; i++) e -= S[r * P + i] * pre[i]; float e1 = e * 2.f * s1g; e *= g0; for (int i = 0; i < P; i++) { float s0 = S[r * P + i], s1 = s0 * g1 + e * pre[i]; if (gl) { Sm[r * P + i] = s1; s1 = s0 * kf + e1 * pre[i]; } S[r * P + i] = s1; } }
        if (op & TWO) { float p2[P + 8]; for (int i = 0; i < P; i++) p2[i] = 0; mv<P, D>(w + at[28], felt, p2); if ((op & STILL) && felt[D + K] > 0) for (int i = 0; i < P; i++) p2[i] += w[at[31] + i]; if (op & BIND) turn_(w + at[33], around, was, p2); mv<P, XU>(w + at[27], around, p2); if ((op & PAST) && !(op & BANK)) mv<P, 17>(w + at[30], was, p2); for (int i = 0; i < P; i++) p2[i] = tanhf(p2[i]) * .2041241452319315f; if (law) { float kk = 0; for (int i = 0; i < P; i++) kk += p2[i] * p2[i]; g0 = lawful(s1g, kk, ew); } if (op & ONCE) { float kk = .02f; for (int i = 0; i < P; i++) kk += p2[i] * p2[i]; g0 = firm / kk; }
          float g0b = g0, g1b = g1, s1b = s1g, kfb = kf; if (op & OWN2) { const float *ow = w + at[36], *ob = w + at[37]; float a0 = ob[0], a1 = ob[1]; for (int i = 0; i < H; i++) { a0 += ow[2 * i] * h[i]; a1 += ow[2 * i + 1] * h[i]; } s1b = sig(a0); kfb = sig(a1); g0b = ew != 1.f ? 2.f * (1.f - kept(-a0, ew)) : 2.f * s1b; g1b = es != 1.f ? kept(a1, es) : kfb; }
          for (int r = 0; r < Q; r++) { float e = tanhf(po[r]); for (int i = 0; i < P; i++) e -= S2[r * P + i] * p2[i]; float e1 = e * 2.f * s1b; e *= g0b; for (int i = 0; i < P; i++) { float s0 = S2[r * P + i], s1 = s0 * g1b + e * p2[i]; if (gl) { S2m[r * P + i] = s1; s1 = s0 * kfb + e1 * p2[i]; } S2[r * P + i] = s1; } }
          for (int k = 0; k < K; k++) { float u[XU], k2[P + 8]; SETTING(u, k); for (int i = 0; i < P; i++) k2[i] = 0; mv<P, D>(w + at[28], x + k * D, k2); if (op & BIND) turn_(w + at[33], u, felt, k2); mv<P, XU>(w + at[27], u, k2); if ((op & PAST) && !(op & BANK)) mv<P, 17>(w + at[30], felt, k2); for (int i = 0; i < P; i++) k2[i] = tanhf(k2[i]); for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S2[r * P + i] * k2[i]; q2[k][r] = s; } }
          if (op & STILL) { float u[XU], k2[P + 8]; for (int i = 0; i < XU; i++) u[i] = 0; for (int i = 0; i < D; i++) u[i] = x[i] + x[D + i] + x[2 * D + i]; u[D + K] = x[33]; for (int i = 0; i < W; i++) u[D + K + 1 + i] = x[24 + i]; for (int i = 0; i < P; i++) k2[i] = w[at[31] + i]; if (op & BIND) turn_(w + at[33], u, felt, k2); mv<P, XU>(w + at[27], u, k2); if ((op & PAST) && !(op & BANK)) mv<P, 17>(w + at[30], felt, k2); for (int i = 0; i < P; i++) k2[i] = tanhf(k2[i]); for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S2[r * P + i] * k2[i]; q2[K][r] = s; } } }
        if ((op & BANK) && (op & SCENE)) { bool fresh_ = x[33] != lampb; for (int i = 0; i < XL; i++) if (x[i] != last[i]) fresh_ = true; if (fresh_) for (int i = 0; i < 17; i++) ctx[i] = felt[i]; lampb = x[33]; }
        if (op & BANK) {      // the joined bank: a cell answers to several senses at once
          const float *pc = w + at[46], *tu = w + at[47], *er = w + at[45]; int met = -1; for (int k = 0; k < (op & STILL ? K + 1 : K); k++) if (felt[D + k] > 0) met = k;
          float did = met >= 0 ? 1.f : 0.f, fade = es != 1.f ? powf(LAMB, es) : LAMB, part = did * fminf(es, 1.f), sh = expf(tu[0]), lt[GB], top = -1e30f, sum = 0;
          for (int g = 0; g < GB; g++) { float lw = lg0 + pc[g], lk = lg1 + pc[GB + g], sw = sig(lw), sk = sig(lk), gw = ew != 1.f ? 2.f * (1.f - kept(-lw, ew)) : 2.f * sw, gk = es != 1.f ? kept(lk, es) : sk, bad = 0, pg[CB]; for (int i = 0; i < CB; i++) pg[i] = met >= 0 ? KU[met * PB + g * CB + i] : 0.f; const Far B = BS + g * Q * CB;      // written under the very key under which it was asked
            for (int r = 0; r < Q; r++) { float e = tanhf(po[r]); for (int i = 0; i < CB; i++) e -= B[r * CB + i] * pg[i]; bad += e * e; for (int i = 0; i < CB; i++) { float s0 = B[r * CB + i], s1 = s0 * gk + gw * e * pg[i]; if (gl) { BM[(g * Q + r) * CB + i] = s1; s1 = s0 * sk + 2.f * sw * e * pg[i]; } B[r * CB + i] = s1; } }
            BR[g] = fade * BR[g] + (op & MEND ? did * mended(1.f - gw, es) : part) * bad / Q; lt[g] = tu[1 + g] - sh * BR[g]; top = fmaxf(top, lt[g]); }
          for (int g = 0; g < GB; g++) { lt[g] = expf(lt[g] - top); sum += lt[g]; } for (int g = 0; g < GB; g++) lt[g] /= sum;
          const Far z = zb; float op_[5][GB]; for (int s = 0; s < 5; s++) for (int g = 0; g < GB; g++) op_[s][g] = sig(er[s * GB + g]);
          { float li[2] = {x[33], 1.f - x[33]}; for (int i = 0; i < PB; i++) z[i] = 0; mv<PB, 2>(w + at[41], li, z); for (int i = 0; i < PB; i++) base[i] = 1.f + op_[2][i / CB] * (tanhf(z[i]) - 1.f); }
          for (int i = 0; i < PB; i++) z[i] = 0; mv<PB, W>(w + at[42], x + 24, z); for (int i = 0; i < PB; i++) base[i] *= 1.f + op_[3][i / CB] * (tanhf(z[i]) - 1.f);
          if (op & PAST) { for (int i = 0; i < PB; i++) z[i] = 0; mv<PB, 17>(w + at[43], op & SCENE ? ctx : felt, z); for (int i = 0; i < PB; i++) base[i] *= 1.f + op_[4][i / CB] * (tanhf(z[i]) - 1.f); }
          for (int k = 0; k < (op & STILL ? K + 1 : K); k++) { float nr[D], none_; const Far ku = KU + k * PB; for (int i = 0; i < D; i++) nr[i] = k < K ? x[(k + 1) % 3 * D + i] + x[(k + 2) % 3 * D + i] : x[i] + x[D + i] + x[2 * D + i];
            for (int i = 0; i < PB; i++) z[i] = k < K ? 0.f : w[at[44] + i]; if (k < K) mv<PB, D>(w + at[38], x + k * D, z); mv<PB, D>(w + at[39], nr, z); for (int i = 0; i < PB; i++) ku[i] = base[i] * (1.f + op_[0][i / CB] * (tanhf(z[i]) - 1.f));
            if (k < K) { float one[K]; for (int i = 0; i < K; i++) one[i] = i == k; for (int i = 0; i < PB; i++) z[i] = 0; mv<PB, K>(w + at[40], one, z); for (int i = 0; i < PB; i++) ku[i] *= 1.f + op_[1][i / CB] * (tanhf(z[i]) - 1.f); }
            for (int g = 0; g < GB; g++) { float s = 1e-4f; for (int i = 0; i < CB; i++) s += ku[g * CB + i] * ku[g * CB + i]; s = 1.f / sqrtf(s); for (int i = 0; i < CB; i++) ku[g * CB + i] *= s; }
            for (int r = 0; r < Q; r++) { float s = 0; for (int g = 0; g < GB; g++) { float y = 0; for (int i = 0; i < CB; i++) y += BS[(g * Q + r) * CB + i] * ku[g * CB + i]; s += lt[g] * y; } (op & BOTH ? q3 : q2)[k][r] = s * 1.7320508075688772f; } } }
        for (int k = 0; k < K; k++) for (int r = 0; r < Q; r++) { float s = 0; for (int i = 0; i < P; i++) s += S[r * P + i] * key[k][i]; q[k][r] = s; } }
      // wishes and worth
      float o0[A]; { const Far u = ub; const float* b = w + at[12]; for (int i = 0; i < 128; i++) u[i] = b[i]; mv<128, H>(w + at[11], h, u); const float *aw = w + at[13], *ab = w + at[14]; for (int c = 0; c < A; c++) o0[c] = ab[2 * c]; for (int i = 0; i < 128; i++) { float s = tanhf(u[i]); for (int c = 0; c < A; c++) o0[c] += aw[8 * i + 2 * c] * s; } }
      { float hs[H + W]; for (int i = 0; i < H; i++) hs[i] = h[i]; for (int i = 0; i < W; i++) hs[H + i] = x[24 + i]; for (int i = 0; i < 128; i++) z0[i] = 0; mv<128, H + W>(w + at[15], hs, z0); }
      if (op & GAINS) { for (int i = 0; i < 128; i++) loud[i] = 0; mv<128, H>(w + at[24], h, loud); for (int i = 0; i < 128; i++) loud[i] = 1.f + tanhf(loud[i]); } else for (int i = 0; i < 128; i++) loud[i] = 1.f;
      const float *tw = w + at[20], *tb = w + at[21], *sb = w + at[17], *wh = w + at[18]; float wish[A] = {0, 0, 0, 0}; for (int k = 0; k < K; k++) { const Far z = zw; for (int i = 0; i < 128; i++) z[i] = z0[i] + sb[i] + wh[k * 128 + i]; mv<128, D>(w + at[16], x + k * D, z); mv<128, Q>(w + at[19], q[k], z); if (op & TWO) mv<128, Q>(w + at[29], q2[k], z); if (op & BOTH) mv<128, Q>(w + at[50], q3[k], z); float s = tb[0]; for (int i = 0; i < 128; i++) s += tw[2 * i] * tanhf(z[i]) * loud[i]; wish[k] = s; } if (op & STILL) { const Far z = zw; const float* rw = w + at[32]; for (int i = 0; i < 128; i++) z[i] = z0[i] + sb[i] + rw[i]; mv<128, Q>(w + at[29], q2[K], z); if (op & BOTH) mv<128, Q>(w + at[50], q3[K], z); float s = tb[0]; for (int i = 0; i < 128; i++) s += tw[2 * i] * tanhf(z[i]) * loud[i]; wish[K] = s; } if (op & LEAD) {
        const float *l0 = L0_, *rk = w + at[49]; float r_ = sig(rk[0]), kp = op & TIME && el != 1.f ? kept(rk[1], el) : sig(rk[1]); for (int i = 0; i < 16; i++) LV[i] *= kp; for (int c = 0; c < A; c++) if (felt[D + A + c] > 0) for (int e_ = 0; e_ < A; e_++) LV[c * 4 + e_] += r_ * (felt[D + e_] - l0[c * 4 + e_] - LV[c * 4 + e_]);
        for (int c = 0; c < A; c++) for (int e_ = 0; e_ < A; e_++) o0[c] += (l0[c * 4 + e_] + LV[c * 4 + e_]) * wish[e_]; }
      else { float all = .1f * (wish[0] + wish[1] + wish[2] + wish[3]); for (int c = 0; c < A; c++) o0[c] += tried >> c & 1 ? wish[map[c]] : .6f * wish[c] + all; }
      { const float* vw = w + at[22]; val = w[at[23]]; for (int i = 0; i < H; i++) val += vw[i] * h[i]; }
      float mean = .25f * (o0[0] + o0[1] + o0[2] + o0[3]), nn = 0; for (int c = 0; c < A; c++) { o0[c] -= mean; nn += o0[c] * o0[c]; } if (FIRM > 0) { nn = 1.f / sqrtf(1.f + nn / (FIRM * FIRM)); for (int c = 0; c < A; c++) o0[c] *= nn; }
      float mx = fmaxf(fmaxf(o0[0], o0[1]), fmaxf(o0[2], o0[3])), sm = 0; for (int c = 0; c < A; c++) sm += expf(o0[c] - mx); float ls = logf(sm) + mx;
      if (flags & GREEDY) { a = 0; for (int c = 1; c < A; c++) if (o0[c] > o0[a]) a = c; } else { float u = g.f(), s = 0; a = A - 1; for (int c = 0; c < A - 1; c++) { s += expf(o0[c] - ls); if (u < s) { a = c; break; } } } lp = o0[a] - ls;
      if (gl) { for (int i = 0; i < H; i++) h[i] = hm[i]; for (int i = 0; i < Q * P; i++) { S[i] = Sm[i]; if (op & TWO) S2[i] = S2m[i]; } if (op & BANK) for (int i = 0; i < GB * Q * CB; i++) BS[i] = BM[i]; }
    }
    int e; bool rt, pr, al; bool mw = false;
    if (kd == RG && wd.probe) { float ml = gcnt[wd.far_lo] > 0 ? gsum[wd.far_lo] / gcnt[wd.far_lo] : 0.f, mh = gcnt[wd.far_hi] > 0 ? gsum[wd.far_hi] / gcnt[wd.far_hi] : 0.f; mw = ml < mh; }
    float ripe_ = kd == RN ? wd.clock / wd.m : 0.f, now_ = wd.now; int food_ = wd.food; float feel, r = wd.step(a, dt, e, rt, pr, al, feel, g); if (op & STRONG) feel = r / dt; if (op & TASTE) feel = wd.savour; if (kd == RG && e < K && wd.o[e] < 2) { int q = wd.o[e] ? wd.far_hi : wd.far_lo; gsum[q] += wd.v[e] * dt; gcnt[q] += dt; }
    if (pr) { asked++; right += rt; touched += a < K; if (mw) { mis++; misright += rt; } } last_alive = al; life_whole += whole(wd.store) * dt; lived += dt;
    if (flags & RECORD) { LP[rec] = flags & TIMING ? ripe_ : lp; VAL[rec] = flags & TIMING ? (e == food_ && !wd.busy ? 1.f : 0.f) + (now_ >= 24 - EP ? 2.f : 0.f) : val; RW[rec] = r; DTS[rec] = dt; FE[rec] = feel; } acts[rec] = a; marks[rec] = al | rt << 1 | pr << 2 | tried << 4; if (wd.busy) for (int q = 0; q < A; q++) if (wd.wire[q] == e) a = q;      // what is felt is the hand that is eating, whatever was chosen meanwhile
   
    for (int i = 0; i < 17; i++) { was[i] = al && (e < K || op & STILL) ? felt[i] : 0.f; felt[i] = 0; } if (al) { if (e < K) for (int i = 0; i < D; i++) felt[i] = wd.look[e * D + i]; felt[D + e] = 1; felt[D + A + a] = 1; felt[16] = feel * 10; if (op & HANDS) { map[a] = e; tried |= 1 << a; } } for (int i = 0; i < XL; i++) last[i] = wd.look[i]; el = dt;
    for (int i = 0; i < XU; i++) around[i] = 0; if (al && e < K) { for (int i = 0; i < D; i++) around[i] = wd.look[(e + 1) % 3 * D + i] + wd.look[(e + 2) % 3 * D + i]; around[D + e] = 1; around[D + K] = lampwas; for (int i = 0; i < W; i++) around[D + K + 1 + i] = soundwas[i]; }
    if (al && e == K && (op & STILL)) { for (int i = 0; i < D; i++) around[i] = wd.look[i] + wd.look[D + i] + wd.look[2 * D + i]; around[D + K] = lampwas; for (int i = 0; i < W; i++) around[D + K + 1 + i] = soundwas[i]; }
  }
  end += (size_t)id * 8; end[0] = right; end[1] = asked; end[2] = touched; end[3] = last_alive; end[4] = misright; end[5] = mis; end[6] = life_whole / lived; end[7] = kd;
}
