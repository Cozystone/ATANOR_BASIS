"""pair_three -> pair_doubt: the hand that doubts itself, in the beat and in the learning (12-30 08:35, seat na).   python give_doubt.py        nothing of pair_three is touched ; DOUBT=0 gives the old hand back, to the last digit
   When her hand goes elsewhere than she had LEARNT, she doubts all she has learnt of her hands, as much as she had been sure of the wrong thing (s) ; and as much as she was wrong about this act altogether (off) she takes what she saw for the truth at once.
   No chosen number.  Both s and off are of the moment (nothing is pushed back through them) ; L0, the rate and the keeping learn as before."""
import os, shutil; from pathlib import Path
H = Path(__file__).resolve().parent; A, B, F9 = H / 'pair_three', H / 'pair_doubt', H.parent / 'nursery' / 'fast9'; B.mkdir(exist_ok=True)
def put(name, t, crlf=False): (B / (name + '.new')).write_text(t, encoding='utf-8', newline=''); os.replace(B / (name + '.new'), B / name)
def R(t, a, b, k=1): assert t.count(a) == k, (a[:90], t.count(a)); return t.replace(a, b)
raw = lambda p: open(p, encoding='utf-8', newline='').read()
for n in ('anyroom.py', 'bank.cu', 'joint.cu', 'engine.py'): put(n, raw(A / n))
t = raw(A / 'plain_5.py')
t = R(t, "        dv = dv + p['hand.pace'][:, 0].sigmoid().view(M, 1, 1, 1) * act_ * (end_ - L0 - dv); lead_ = (dv,);", """        rate_ = p['hand.pace'][:, 0].sigmoid().view(M, 1, 1, 1)
        if DOUBT: did_, had_h, row_h = act_.sum((2, 3)), (st[-1] * act_).sum(2), ((L0 + st[-1]) * act_).sum(2); s_ = ((had_h.amax(-1) - (had_h * end_[:, :, 0]).sum(-1).clamp(min=0)).clamp(0, 1) * did_).detach(); off_ = ((row_h.amax(-1) - (row_h * end_[:, :, 0]).sum(-1)).clamp(0, 1) * did_).detach(); dv = dv * (1 - s_)[..., None, None]; rate_ = rate_ + (1 - rate_) * off_[..., None, None]      # the hand that doubts itself (12-30, give_doubt.py)
        dv = dv + rate_ * act_ * (end_ - L0 - dv); lead_ = (dv,);""")
i = t.index('def mended('); t = t[:i] + "DOUBT = __import__('os').environ.get('DOUBT', '1') == '1'\n" + t[i:]; compile(t, 'plain_5', 'exec'); put('plain_5.py', t)
c = raw(F9 / 'lead.cu'); nl = '\r\n' if '\r\n' in c else '\n'; c = c.replace('\r\n', '\n')
c = R(c, 'extern "C" __global__ void lead_fwd(', """// the hand that doubts itself (12-30, give_doubt.py): D what she had learnt before this look ; s how sure of another end than the one that came (all she has learnt of her hands is put down by it), off how wrong altogether (so much of what came is taken for the truth at once)
F_ void doubt_(const float* x, const float* l0, const float* D, float* s, float* off) {
  *s = *off = 0.f; for (int a = 0; a < 4; a++) if (x[46 + a] > 0) { float hi = -1e9f, got = 0.f, top = -1e9f, put = 0.f; for (int e = 0; e < 4; e++) { float d = D[a * 4 + e], w = l0[a * 4 + e] + d; hi = fmaxf(hi, d); got += d * x[42 + e]; top = fmaxf(top, w); put += w * x[42 + e]; } *s = fminf(fmaxf(hi - fmaxf(got, 0.f), 0.f), 1.f); *off = fminf(fmaxf(top - put, 0.f), 1.f); }
}
extern "C" __global__ void lead_fwd(""")
c = R(c, "for (int i = 0; i < 16; i++) D[i] *= kp;", "float s, off; doubt_(x, l0, D, &s, &off); float q = r + (1.f - r) * off; for (int i = 0; i < 16; i++) D[i] *= kp * (1.f - s);")
c = R(c, "D[a * 4 + e] += r * (x[42 + e] - l0[a * 4 + e] - D[a * 4 + e]);", "D[a * 4 + e] += q * (x[42 + e] - l0[a * 4 + e] - D[a * 4 + e]);")
c = R(c, "dk = 0.f; for (int i = 0; i < 16; i++) { B[i] += d[i]; g0[i] += d[i]; }", "dk = 0.f, D[16], s, off; for (int i = 0; i < 16; i++) { B[i] += d[i]; g0[i] += d[i]; D[i] = was ? was[i] - l0[i] : 0.f; } doubt_(x, l0, D, &s, &off); float q = r + (1.f - r) * off; for (int i = 0; i < 16; i++) D[i] *= 1.f - s;")
c = R(c, "float dec = was ? kp * (was[i] - l0[i]) : 0.f; gr += B[i] * (x[42 + e] - l0[i] - dec); g0[i] -= r * B[i]; B[i] *= 1.f - r; }", "gr += B[i] * (x[42 + e] - l0[i] - kp * D[i]) * (1.f - off); g0[i] -= q * B[i]; B[i] *= 1.f - q; }")
c = R(c, "{ if (was) dk += B[i] * (was[i] - l0[i]); B[i] *= kp; }", "{ dk += B[i] * D[i]; B[i] *= kp * (1.f - s); }")
put('lead.cu', c.replace('\n', nl))
g = raw(H / 'gift.py'); a = "        if m.__name__ == 'anyroom':"
if "'lead.cu'" not in g: g = R(g, a, "        t = t.replace(\"(HERE / 'lead.cu').read_text()\", f\"Path(r'{G / 'lead.cu'}').read_text()\") if (G / 'lead.cu').exists() and __import__('os').environ.get('DOUBT', '1') == '1' else t      # 12-30 08:35 (na): only a folder that has one of its own (pair_doubt)\n" + a); compile(g, 'gift', 'exec'); (H / 'gift.new').write_text(g, encoding='utf-8', newline=''); os.replace(H / 'gift.new', H / 'gift.py'); print('gift.py: one line more')
print('pair_doubt written')
