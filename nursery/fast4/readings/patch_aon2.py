# gift 262144, second form (12-25 07:58): all or none in the core only, and how far a gate opens counts by its square: what a gate of the core does at a look counts for e + (1 - e) o^2 seconds.  The sheets fade and are written by the seconds alone.  (first form, reared in tlook10: the fourth power, in the core and in the fading of the sheets; read those infants with fast4_before_glance/)
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    return p, s
D_ = [patch('life.cu', [
 ("// AON: all or none: with TIME, a gate of the core (or the fading of the sheets) that opens nearly all the way finishes however short the look, one that opens a little opens by the second: time counted = s + max(1 - s, 0) x (how far it opens)^4.  No wire is added.  Writing goes by the second", "// AON: all or none: with TIME, a gate of the core that opens nearly all the way finishes however short the look, one that opens a little opens by the second: time counted = s + max(1 - s, 0) x (how far it opens)^2.  No wire is added.  The sheets go by the second"),
 ("float o = 1.f / (1.f + expf(x)); o *= o; return e + (1.f - e) * o * o; }", "float o = 1.f / (1.f + expf(x)); return e + (1.f - e) * o * o; }"),
 ("g1 = es != 1.f ? kept(g1, op & AON ? whole_(g1, es) : es) : sig(g1);", "g1 = es != 1.f ? kept(g1, es) : sig(g1);"),
]), patch('learn.cu', [
 ("z = kept(a, c_[0] + (1.f - c_[0]) * o1 * o1 * o1 * o1)", "z = kept(a, c_[0] + (1.f - c_[0]) * o1 * o1)"),
 ("o4 = (opts[m] & AON) && e0 < 1.f ? op_ * op_ * op_ * op_ : 0.f, ec = e0 + (1.f - e0) * o4, z = expf(ec * lz)", "o2 = (opts[m] & AON) && e0 < 1.f ? op_ * op_ : 0.f, ec = e0 + (1.f - e0) * o2, z = expf(ec * lz)"),
 ("(o4 > 0.f ? 4.f * (1.f - e0) * o4 * z1 * lz : 0.f)", "(o2 > 0.f ? 2.f * (1.f - e0) * o2 * z1 * lz : 0.f)"),
 ("z * lz * (1.f - o4);", "z * lz * (1.f - o2);"),
 ("fo = (opts[m] & AON) && EL[row] < 1.f ? sig(-j[25]) : 0.f, k = kept(j[25], EL[row] + (1.f - EL[row]) * fo * fo * fo * fo);", "k = kept(j[25], EL[row]);"),
 ("e0 = EL[row], fo = sig(-j[25]), o4 = (opts[m] & AON) && e0 < 1.f ? fo * fo * fo * fo : 0.f, el = e0 + (1.f - e0) * o4, sg = sig(j[24])", "e0 = EL[row], sg = sig(j[24])"),
 ("k = kept(j[25], el), dk = 0.f", "k = kept(j[25], e0), dk = 0.f"),
 ("oj[25] += dk * k * (el * fo - (o4 > 0.f ? 4.f * (1.f - e0) * o4 * (1.f - fo) * lsig(j[25]) : 0.f)); dE[row * 2] = dk * k * lsig(j[25]) * (1.f - o4);", "oj[25] += dk * k * e0 * sig(-j[25]); dE[row * 2] = dk * k * lsig(j[25]);"),
]), patch('plain_5.py', [
 ("((1 - ec[..., None]).relu() * (1 - z) ** 4 if opts & 262144 else 0.)", "((1 - ec[..., None]).relu() * (1 - z) ** 2 if opts & 262144 else 0.)"),
 ("keep = keep ** (es + ((1 - es).relu() * (1 - keep) ** 4 if opts & 262144 else 0.)) if timed else keep;", "keep = keep ** es if timed else keep;"),
])]
for p, s in D_: p.write_text(s, encoding='utf-8', newline='\n'); print(p, 'patched')
