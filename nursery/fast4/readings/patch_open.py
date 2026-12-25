# gift 8388608 (12-25 08:58), with 524288 and 1048576: in the core's thought (not in what stays) a gate that opens nearly all the way finishes, however short the look; one that opens a little goes by the second
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b in L: assert s.count(a) == 1, (f, s.count(a), a[:140]); s = s.replace(a, b)
    return p, s
D_ = [patch('life.cu', [
 ("STRONG = 16777216 };", "STRONG = 16777216, OPEN = 8388608 };      // OPEN: with GLANCE and PRESENT, the core's thought finishes what its gates open wide; what stays goes by the seconds\n               "),
 ("h[i] = op & PRESENT ? hm[i] :", "h[i] = op & OPEN ? c + kept(xw[H + i] + hw[H + i], whole_(xw[H + i] + hw[H + i], ec)) * (h[i] - c) : op & PRESENT ? hm[i] :"),
]), patch('learn.cu', [
 ("#define PRESENT 1048576", "#define OPEN_ 8388608      // the core's thought finishes what its gates open wide\n#define PRESENT 1048576"),
 ("HA[rt * H + i] = (opts[m] & GLANCE) && !(opts[m] & PRESENT) && el < 1.f ?", "float ow = sig(-a); HA[rt * H + i] = (opts[m] & GLANCE) && (opts[m] & OPEN_) && el < 1.f ? c + kept(a, el + (1.f - el) * ow * ow) * (o - c) : (opts[m] & GLANCE) && !(opts[m] & PRESENT) && el < 1.f ?"),
 ("z1 = expf(lz); if (!((opts[m] & GLANCE) && !(opts[m] & PRESENT) && e0 < 1.f)) { g += ga; ga = 0.f; } float dc = (g * -expm1f(ec * lz) + ga * op_) * (1 - c * c);", "z1 = expf(lz); bool wide = (opts[m] & GLANCE) && (opts[m] & OPEN_) && e0 < 1.f; if (!wide && !((opts[m] & GLANCE) && !(opts[m] & PRESENT) && e0 < 1.f)) { g += ga; ga = 0.f; } float et = wide ? e0 + (1.f - e0) * op_ * op_ : 1.f, zt = wide ? expf(et * lz) : z1, dt_ = wide ? et * op_ - 2.f * (1.f - e0) * op_ * op_ * z1 * lz : op_; float dc = (g * -expm1f(ec * lz) + ga * (wide ? -expm1f(et * lz) : op_)) * (1 - c * c);"),
 ("+ ga * z1 * op_); o[3 * H] = dc * r; gz[(size_t)row * H + i] = g * z + ga * z1;", "+ ga * zt * dt_); o[3 * H] = dc * r; gz[(size_t)row * H + i] = g * z + ga * zt;"),
]), patch('plain_5.py', [
 ("z = z1 ** ec[..., None].clamp(min=1) if gl and not opts & 1048576 else z;", "z = z1 ** (ec[..., None] + (1 - ec[..., None]).relu() * (1 - z1) ** 2) if gl and opts & 8388608 else z1 ** ec[..., None].clamp(min=1) if gl and not opts & 1048576 else z;"),
])]
for p, s in D_: p.write_text(s, encoding='utf-8', newline='\n'); print(p, 'patched')
