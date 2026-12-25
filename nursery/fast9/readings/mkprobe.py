"""fastp = fast9 with switches (PROBE, an environment variable) for finding where the loss at quick looks comes from; exam only, never reared."""
from pathlib import Path
R = Path('fastp')
def ch(f, pairs):
    p = R / f; t = p.read_text(encoding='utf-8')
    for x in pairs: a, b, n = (*x, 1)[:3]; assert t.count(a) == n, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
ch('life.cu', [
 ('#define SCENE 2097152 ', '#ifndef PROBE\n#define PROBE 0\n#endif\n#define SCENE 2097152 '),
 ('float BR[GB], LV[16],', 'bool freshp = false, freshn = false; float lampq = -1.f; int alast = 3; float BR[GB], LV[16],'),
 ('      // how much of a step this look counts for\n', '      freshp = freshn; freshn = x[33] != lampq; for (int i = 0; i < XL; i++) if (x[i] != last[i]) freshn = true; lampq = x[33];\n'),
 ('ew = el + (1.f - el) * sig(s2); }', 'ew = el + (1.f - el) * sig(s2); } if (PROBE & 64) ec = 1.f; if (PROBE & 128) ec = freshn ? 1.f : 1e-3f;'),
 ('g1 = es != 1.f ? kept(g1, es) : sig(g1);', 'g1 = es != 1.f ? kept(g1, es) : sig(g1); if (PROBE & 4) g0 = 2.f * s1g; if (PROBE & 8) g0 = freshp ? 2.f * s1g : 0.f;'),
 ('gk = es != 1.f ? kept(lk, es) : sk, bad = 0,', 'gk = es != 1.f ? kept(lk, es) : sk, bad = 0; if (PROBE & 1) gw = 2.f * sw; if (PROBE & 2) gw = freshp ? 2.f * sw : 0.f; float'),
 ('part = did * fminf(es, 1.f),', 'part = PROBE & 32 ? did * (freshp ? 1.f : 0.f) : did * fminf(es, 1.f),'),
 ('if (gl) { for (int i = 0; i < H; i++) h[i] = hm[i];', 'if ((PROBE & 16) && !freshn) a = alast; alast = a; if (gl) { for (int i = 0; i < H; i++) h[i] = hm[i];')])
ch('engine.py', [("LIFE = rt.build((HERE / 'life.cu').read_text())", "LIFE = rt.build((HERE / 'life.cu').read_text(), (f\"-DPROBE={os.environ.get('PROBE', '0')}\",))")])
