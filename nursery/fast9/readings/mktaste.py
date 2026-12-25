"""fast9: gift 4194304 (TASTE): what is felt of an act is what it did to the body (food, harm, a second of it), not how much better off the infant is for it; a full belly dulls the second (worth is flat there), not the first.  What it lives for (the reward) stays its own wholeness.
gift 134217728 (MEND): how badly a sheet foresaw is counted by the share of the error that this look mended, so that a second cut into four looks counts as one second."""
from pathlib import Path
R = Path('fast9')
def ch(f, pairs):
    p = R / f; t = p.read_text(encoding='utf-8')
    for x in pairs: a, b, n = (*x, 1)[:3]; assert t.count(a) == n, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
SH = 'float mended(float k, float dt) { if (dt >= 1.f) return 1.f; float L = 2.f * logf(fminf(fmaxf(fabsf(k), 1e-6f), .999999f)); return expm1f(L) / expm1f(L / dt); }      // of the error a whole second would have counted, the share this look counts for: k, what is left of the error after it; the shares of a second cut into looks add up to one'
ch('life.cu', [
 ('#define SCENE 2097152 ', '#define TASTE 4194304      // what is felt of an act is what it did to the body, not how much better off the infant is for it\n#define MEND 134217728      // how badly a sheet foresaw is counted by the share of the error this look mended\n#define SCENE 2097152 '),
 ('F_ float whole(float s) {', 'F_ ' + SH + '\nF_ float whole(float s) {'),
 ('float sway, now, clock, ate, meal, mealw;', 'float savour, sway, now, clock, ate, meal, mealw;'),
 ('feel = lump ? r : r / dt; return r;', 'feel = lump ? r : r / dt; savour = al ? dv / dt : 0.f; return r;'),
 ('if (op & STRONG) feel = r / dt;', 'if (op & STRONG) feel = r / dt; if (op & TASTE) feel = wd.savour;'),
 ('BR[g] = fade * BR[g] + part * bad / Q;', 'BR[g] = fade * BR[g] + (op & MEND ? did * mended(1.f - gw, es) : part) * bad / Q;')])
ch('bank.cu', [
 ('#define F_ __device__ __forceinline__\n', '#define F_ __device__ __forceinline__\n#define MEND 134217728\nF_ ' + SH + '\n'),
 ('did[row] * fminf(el, 1.f) * bad / Q;', 'did[row] * (opts[m] & MEND ? mended(1.f - gw, el) : fminf(el, 1.f)) * bad / Q;')])
ch('engine.py', [("SCENE = 2097152      #", "TASTE = 4194304      # gift 4194304: what is felt of an act is what it did to the body (food, harm), a second of it, not how much better off the infant is for it: a full belly dulls the second, not the first (12-25 16:50)\nMEND = 134217728      # gift 134217728: how badly a sheet of the bank foresaw is counted by the share of the error this look mended, so that a second cut into looks counts as one (12-25 16:50)\nSCENE = 2097152      #")])
ch('plain_5.py', [
 ("SCENE = 2097152      # gift", "TASTE = 4194304      # gift 4194304: what is felt of an act is what it did to the body, not how much better off the infant is for it (the worlds give it as w.taste)\nMEND = 134217728      # gift 134217728: how badly a sheet foresaw is counted by the share of the error this look mended\nSCENE = 2097152      # gift"),
 ('not opts & (134217728 | 16384', 'not opts & (16384'),
 ("Lr = (LAMB ** one_[..., None] * Lr + did * one_.clamp(max=1)[..., None] * (raw_ ** 2).mean(3)).detach();", "Lr = (LAMB ** one_[..., None] * Lr + did * (mended(1 - 2 * (1 - (-lw_).sigmoid() ** one_[..., None]), one_[..., None]) if opts & MEND else one_.clamp(max=1)[..., None]) * (raw_ ** 2).mean(3)).detach();"),
 ("def fresh(M, n, dt=torch.float32, opts=0):", "def mended(k, dt): L = 2 * k.abs().clamp(1e-6, .999999).log(); return torch.where(dt >= 1, torch.ones_like(L), torch.expm1(L) / torch.expm1(L / dt))\ndef fresh(M, n, dt=torch.float32, opts=0):")])
