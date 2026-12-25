# 12-25 09:17: a childhood setting, not a gift: green=.12 -> in the lived food room, touching the food before it is ripe costs .12 of the belly a second more (unripe fruit is bitter).  The exam room is as it was
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b in L: assert s.count(a) == 1, (f, s.count(a), a[:140]); s = s.replace(a, b)
    return p, s
D_ = [patch('life.cu', [
 ("clock = 0.f; bad = false; } else clock += dt; }", "clock = 0.f; bad = false; } else { if (!hid && !ripe && e == food) dv -= .01f * (form3 >> 24 & 127) * dt; clock += dt; } }      // form[3], fourth byte: how much more the unripe fruit costs in the lived food room, in hundredths of the belly a second"),
]), patch('rear.py', [
 ("round(1000 * float(j['miss'])) << 16] for j in JOBS]", "round(1000 * float(j['miss'])) << 16 | round(100 * float(j['green'])) << 24] for j in JOBS]"),
 ("runs=0, meets=0, miss=0,", "runs=0, meets=0, green=0, miss=0,"),
 ("'runs', 'meets', 'miss',", "'runs', 'meets', 'green', 'miss',"),
])]
for p, s in D_: p.write_text(s, encoding='utf-8', newline='\n'); print(p, 'patched')
