# gift 1048576 with 524288 (12-25 08:12): only what is recalled is made of a whole second of the look; the core itself stays in the present (it is the clock) and moves on by the seconds gone by
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    return p, s
D_ = [patch('life.cu', [
 ("GLANCE = 524288 };", "GLANCE = 524288, PRESENT = 1048576 };      // PRESENT: with GLANCE, only the sheets are read as after a whole second of the look; the core stays in the present and moves on by the seconds gone by\n               "),
 ("h[i] = c + sig(xw[H + i] + hw[H + i]) * (h[i] - c); } else h[i] = c + z * (h[i] - c); } }", "h[i] = op & PRESENT ? hm[i] : c + sig(xw[H + i] + hw[H + i]) * (h[i] - c); } else h[i] = c + z * (h[i] - c); } }"),
]), patch('learn.cu', [
 ("#define GLANCE 524288 ", "#define PRESENT 1048576      // with GLANCE: the core stays in the present, only the sheets are read as after a whole second\n#define GLANCE 524288 "),
 ("HA[rt * H + i] = (opts[m] & GLANCE) && el < 1.f ?", "HA[rt * H + i] = (opts[m] & GLANCE) && !(opts[m] & PRESENT) && el < 1.f ?"),
 ("if (!((opts[m] & GLANCE) && e0 < 1.f)) { g += ga; ga = 0.f; }", "if (!((opts[m] & GLANCE) && !(opts[m] & PRESENT) && e0 < 1.f)) { g += ga; ga = 0.f; }"),
]), patch('plain_5.py', [
 ("z = z1 ** ec[..., None].clamp(min=1) if gl else z;", "z = z1 ** ec[..., None].clamp(min=1) if gl and not opts & 1048576 else z;"),
])]
for p, s in D_: p.write_text(s, encoding='utf-8', newline='\n'); print(p, 'patched')
