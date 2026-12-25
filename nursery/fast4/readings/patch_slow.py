# gift 131072 (12-25 07:20): with the three gates, what the sheets keep always goes by the second: forgetting follows the clock, taking in and writing down can be done at a glance
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:160]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('life.cu', [
 ("LAW = 65536 };", "LAW = 65536, SLOW = 131072 };      // SLOW: with EVENT, what the sheets keep always goes by the second (two gates instead of three): forgetting follows the clock, taking in and writing down can be done at a glance\n          "),
 ("es = el + (1.f - el) * sig(s1);", "if (!(op & SLOW)) es = el + (1.f - el) * sig(s1);"),
])
patch('learn.cu', [
 ("#define EVENT 32768\n", "#define EVENT 32768\n#define SLOW 131072\n"),
 ("if (more > 0) for (int k = 0; k < 3; k++) { s_[k]", "if (more > 0) for (int k = 0; k < 3; k++) if (k != 1 || !(opts[m] & SLOW)) { s_[k]"),
])
s = Path('fast4/plain_5.py').read_text(encoding='utf-8'); i = s.index("lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid()"); print(s[max(0, i - 300):i + 200])
s = Path('fast4/engine.py').read_text(encoding='utf-8'); i = s.index('EVENT'); print(s[max(0, i - 700):i + 200])
s = Path('fast4/t26.py').read_text(encoding='utf-8'); i = s.index('36105'); print(s[max(0, i - 200):i + 200])
