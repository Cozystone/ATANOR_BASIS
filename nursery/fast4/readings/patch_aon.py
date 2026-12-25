# gift 262144 (12-25 07:38): all or none.  What a gate of the core, or the fading of the sheets, does at a look counts for e + (1 - e) x o^4 seconds, e the seconds gone by, o how far this gate opens at this look: a gate that opens nearly all the way finishes however short the look, one that opens a little goes by the second.  No wire, no signal is added.  How firmly is written goes by the second
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('life.cu', [
 ("SLOW = 131072 };", "SLOW = 131072, AON = 262144 };      // AON: all or none: with TIME, a gate of the core (or the fading of the sheets) that opens nearly all the way finishes however short the look, one that opens a little opens by the second: time counted = s + max(1 - s, 0) x (how far it opens)^4.  No wire is added.  Writing goes by the second\n          "),
 ("F_ float lawful(", "F_ float whole_(float x, float e) { if (e >= 1.f) return e; float o = 1.f / (1.f + expf(x)); o *= o; return e + (1.f - e) * o * o; }      // all or none: x the gate that keeps\nF_ float lawful("),
 ("z = ec != 1.f ? kept(xw[H + i] + hw[H + i], ec)", "z = ec != 1.f ? kept(xw[H + i] + hw[H + i], op & AON ? whole_(xw[H + i] + hw[H + i], ec) : ec)"),
 ("g1 = es != 1.f ? kept(g1, es) : sig(g1);", "g1 = es != 1.f ? kept(g1, op & AON ? whole_(g1, es) : es) : sig(g1);"),
])
patch('learn.cu', [
 ("#define SLOW 131072\n", "#define SLOW 131072\n#define AON 262144\n"),
 ("z = kept(a, c_[0]), c = tanhf(x[2 * H] + r * s)", "o1 = (opts[m] & AON) && c_[0] < 1.f ? sig(-a) : 0.f, z = kept(a, c_[0] + (1.f - c_[0]) * o1 * o1 * o1 * o1), c = tanhf(x[2 * H] + r * s)"),
 ("float ec = EC[rt * 7], r = sv[0], lz = sv[H], z = expf(ec * lz),", "float e0 = EC[rt * 7], r = sv[0], lz = sv[H], op_ = -expm1f(lz), o4 = (opts[m] & AON) && e0 < 1.f ? op_ * op_ * op_ * op_ : 0.f, ec = e0 + (1.f - e0) * o4, z = expf(ec * lz),"),
 ("o[2 * H] = g * (h0 - c) * z * ec * -expm1f(lz);", "o[2 * H] = g * (h0 - c) * z * (ec * op_ - (o4 > 0.f ? 4.f * (1.f - e0) * o4 * expf(lz) * lz : 0.f));"),
 ("acc[i] = g * (h0 - c) * z * lz;", "acc[i] = g * (h0 - c) * z * lz * (1.f - o4);"),
 ("k = kept(j[25], EL[row]);", "fo = (opts[m] & AON) && EL[row] < 1.f ? sig(-j[25]) : 0.f, k = kept(j[25], EL[row] + (1.f - EL[row]) * fo * fo * fo * fo);"),
 ("float ew = fabsf(EW[row]), el = EL[row], sg = sig(j[24]), k = kept(j[25], el),", "float ew = fabsf(EW[row]), e0 = EL[row], fo = sig(-j[25]), o4 = (opts[m] & AON) && e0 < 1.f ? fo * fo * fo * fo : 0.f, el = e0 + (1.f - e0) * o4, sg = sig(j[24]), k = kept(j[25], el),"),
 ("oj[25] = dk * k * el * sig(-j[25]); dE[row * 2] = dk * k * lsig(j[25]);", "oj[25] = dk * k * (el * fo - (o4 > 0.f ? 4.f * (1.f - e0) * o4 * (1.f - fo) * lsig(j[25]) : 0.f)); dE[row * 2] = dk * k * lsig(j[25]) * (1.f - o4);"),
])
patch('plain_5.py', [
 ("z = z ** ec[..., None] if timed else z;", "z = z ** (ec[..., None] + ((1 - ec[..., None]).relu() * (1 - z) ** 4 if opts & 262144 else 0.)) if timed else z;"),
 ("keep = keep ** es if timed else keep;", "keep = keep ** (es + ((1 - es).relu() * (1 - keep) ** 4 if opts & 262144 else 0.)) if timed else keep;"),
])
patch('engine.py', [("EVENT, LAW, SLOW, XL, XU = ", "EVENT, LAW, SLOW, AON, XL, XU = "), ("65536, 131072, 24, D + K + 1 + W", "65536, 131072, 262144, 24, D + K + 1 + W")])
