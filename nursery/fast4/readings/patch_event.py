# gift 32768 EVENT: how much of a whole step a look counts for is the infant's own to learn (12-25 06:2x).  time counted = seconds + (1 - seconds) x gate; two gates (for the core, for the sheets) that hear the scene and the core
from pathlib import Path
def patch(f, L):
    p = Path('fast4') / f; s = p.read_text(encoding='utf-8')
    for a, b, *n in L:
        n = n[0] if n else 1; c = s.count(a); assert c == n, (f, c, a[:140]); s = s.replace(a, b)
    p.write_text(s, encoding='utf-8', newline='\n'); print(f, 'patched')
patch('life.cu', [
 ("ONCE = 16384 };", "ONCE = 16384, EVENT = 32768 };      // EVENT: with TIME, the infant learns how much of a whole step a look counts for: time counted = s + (1 - s) x gate, s the seconds since the last look, one gate for the core and one for the sheets, both hearing the scene and the core (2 x 228 wires, at birth nearly shut: by the second).  What goes on is lived by the second, what is new can be taken in whole however short the look\n     "),
 ("      // the core\n      { float xw[3 * H]", "      // how much of a step this look counts for\n      float ec = el, es = el; if ((op & EVENT) && timed) { const float *bw = w + at[34], *bb = w + at[35]; float s0 = bb[0], s1 = bb[1]; for (int i = 0; i < NX; i++) { s0 += bw[2 * i] * x[i]; s1 += bw[2 * i + 1] * x[i]; } for (int i = 0; i < H; i++) { s0 += bw[2 * (NX + i)] * h[i]; s1 += bw[2 * (NX + i) + 1] * h[i]; } ec = el + (1.f - el) * sig(s0); es = el + (1.f - el) * sig(s1); }\n      // the core\n      { float xw[3 * H]"),
 ("z = timed ? kept(xw[H + i] + hw[H + i], el)", "z = timed ? kept(xw[H + i] + hw[H + i], ec)"),
 ("g0 = timedw ? 2.f * (1.f - kept(-g0, el)) : 2.f * sig(g0);", "g0 = timedw ? 2.f * (1.f - kept(-g0, es)) : 2.f * sig(g0);"),
 ("g1 = timed ? kept(g1, el) : sig(g1);", "g1 = timed ? kept(g1, es) : sig(g1);"),
])
patch('learn.cu', [
 ("extern \"C\" __global__ void cell_fwd(int M, int b, int T, int t, const float* XW, const float* hw, float* HS, float* SV, const float* EL) {", "#define HX (3 * H + 2)      // the core's inputs and two more: the gates by which a look counts for more than its seconds (gift 32768)\n#define HD (4 * H + 2)\n#define EVENT 32768\nextern \"C\" __global__ void cell_fwd(int M, int b, int T, int t, const float* XW, const float* hw, float* HS, float* SV, const float* EL, float* EC, const int* opts) {      // EC  M T b 4: the time counted by the core, by the sheets, and how both follow their gates"),
 ("const float *x = XW + rt * 3 * H + i, *q = hw + (size_t)row * 3 * H + i; float *sv = SV + rt * 4 * H + i;", "const float *x = XW + rt * HX + i, *q = hw + (size_t)row * HX + i; float *sv = SV + rt * 4 * H + i, el = EL[rt], ec = el, es = el, d0 = 0, d1 = 0; if ((opts[m] & EVENT) && el != 1.f) { const float *x0 = XW + rt * HX + 3 * H, *q0 = hw + (size_t)row * HX + 3 * H; float s0 = sig(x0[0] + q0[0]), s1 = sig(x0[1] + q0[1]); ec = el + (1.f - el) * s0; es = el + (1.f - el) * s1; d0 = (1.f - el) * s0 * (1.f - s0); d1 = (1.f - el) * s1 * (1.f - s1); } if (i == 0) { float* o = EC + rt * 4; o[0] = ec; o[1] = es; o[2] = d0; o[3] = d1; }"),
 ("z = kept(x[H] + q[H], EL[rt])", "z = kept(x[H] + q[H], ec)"),
 ("const float* DY, const float* cr, float* gz, float* DD, const float* EL) {      // cr: what comes back from the beat after; gz: the part that goes straight on", "const float* DY, const float* cr, float* gz, float* DD, const float* EC, const int* opts) {      // cr: what comes back from the beat after; gz: the part that goes straight on.  DD  M T b HD: c r z s, then the two gates of the time counted (the second is filled in before)\n  __shared__ float acc[H];"),
 ("float* o = DD + rt * 4 * H + i;", "float *o = DD + rt * HD + i, ec = EC[rt * 4];"),
 ("float el = EL[rt], open = el == 1.f ? 1 - z : -el * expm1f(logf(fmaxf(z, 1e-37f)) / el);", "float lz = logf(fmaxf(z, 1e-37f)), open = ec == 1.f ? 1 - z : -ec * expm1f(lz / ec);"),
 ("gz[(size_t)row * H + i] = g * z;", "gz[(size_t)row * H + i] = g * z;\n  if (opts[m] & EVENT) { acc[i] = g * (h0 - c) * z * lz / ec; __syncthreads(); if (i == 0) { float s_ = 0; for (int k = 0; k < H; k++) s_ += acc[k]; o[4 * H] = s_ * EC[rt * 4 + 2]; } } else if (i == 0) o[4 * H] = 0.f;"),
 ("float* dJ, float* dKY, const float* EL, const float* EW) {", "float* dJ, float* dKY, const float* EL, const float* EW, float* dE) {      // dE  M T b 2: what the time counted for keeping and for writing should have been moved by"),
 ("oj[24] = dg * ratio; oj[25] = dk * k * el * (1 - sk);", "oj[24] = dg * ratio; oj[25] = dk * k * el * (1 - sk); dE[row * 2] = -dk * k * log1pf(expf(-j[25])); dE[row * 2 + 1] = dg * qe * log1pf(expf(j[24])) / fmaxf(1.f - qe, 1e-7f);"),
])
patch('engine.py', [
 ("BIND, ONCE, XL, XU = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24,", "BIND, ONCE, EVENT, XL, XU = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 24,"),
 ("('bind.weight', (P, XU + 17))]; ZERO", "('bind.weight', (P, XU + 17)), ('beat.weight', (2, NX + H)), ('beat.bias', (2,))]; ZERO"),
 ("generator=torch.Generator().manual_seed(920000 + int(s) + 10000 * len(k))) * 2 - 1) * r).to(DEV)\n    return th", "generator=torch.Generator().manual_seed(920000 + int(s) + 10000 * len(k))) * 2 - 1) * r).to(DEV)\n    a, b, z = OFF['beat.weight']; c, d, z = OFF['beat.bias']; th[:, c:d] = -2.      # at birth a look counts for its seconds and an eighth of what is missing to a whole step\n    for m, s in enumerate(seeds): th[m, a:b] = ((torch.rand(b - a, generator=torch.Generator().manual_seed(3000000 + int(s))) * 2 - 1) * .07).to(DEV)\n    return th"),
 ("put(strips(part('bind.weight'))); return", "put(strips(part('bind.weight'))); put(part('beat.weight').T); put(part('beat.bias')); return"),
 ("XW = torch.baddbmm(p['cell.bias_ih_l0'][:, None], Xf, tr(p['cell.weight_ih_l0']));", "bw = p['beat.weight']; EC = e(M, T, b, 4); XW = torch.baddbmm(torch.cat([p['cell.bias_ih_l0'], p['beat.bias']], 1)[:, None], Xf, tr(torch.cat([p['cell.weight_ih_l0'], bw[:, :, :NX]], 1)));"),
 ("Wh, bh, hw = tr(p['cell.weight_hh_l0']).contiguous(), p['cell.bias_hh_l0'][:, None], e(M, b, H3)", "Wh, bh, hw = tr(torch.cat([p['cell.weight_hh_l0'], bw[:, :, NX:]], 1)).contiguous(), f_.pad(p['cell.bias_hh_l0'], (0, 2))[:, None], e(M, b, H3 + 2)"),
 ("LEARN.cell_fwd(M * b * H, M, b, T, t, XW, hw, HS, SV, EL, block=H)", "LEARN.cell_fwd(M * b * H, M, b, T, t, XW, hw, HS, SV, EL, EC, opts, block=H)", 2),
 ("        del XW; Y = HS[:, 1:].reshape(M, N, H)\n    pw = p['pre.weight'];", "        del XW; Y = HS[:, 1:].reshape(M, N, H)\n    evs = bool(((opts & EVENT) > 0).any()); tw = (((opts & EVENT) > 0) & ((opts & TIME) > 0) & ((opts & TRACE) == 0)).view(M, 1, 1)\n    if evs: assert not turns; EL = EC[..., 1].contiguous(); EW = torch.where(tw, EL * EW.sign(), EW).contiguous()      # from here on the time the sheets count\n    dE, dE2 = e(M, N, 2), None\n    pw = p['pre.weight'];"),
 ("XWt = tr(WR).contiguous(), XW.view(M, T, b, H3)", "XWt = tr(WR).contiguous(), XW.view(M, T, b, H3 + 2)"),
 ("if t: XWt[:, t].baddbmm_(RQ[:, t], WRt)", "if t: XWt[:, t, :, :H3].baddbmm_(RQ[:, t], WRt)"),
 ("torch.bmm(DZK, r2), dJ2, dKY2, EL, EW, block=128)", "torch.bmm(DZK, r2), dJ2, dKY2, EL, EW, dE2 := e(M, N, 2), block=128)"),
 ("DD = e(M, T, b, 4 * H); cr, gs = torch.zeros(M, b, H, device=DEV), e(M, b, H); Wb = p['cell.weight_hh_l0'].contiguous();", "DD = e(M, T, b, 4 * H + 2); cr, gs = torch.zeros(M, b, H, device=DEV), e(M, b, H); Wb = torch.cat([p['cell.weight_hh_l0'], bw[:, :, NX:]], 1).contiguous();"),
 ("LEARN.sheet_bwd(M * b, M, b, T, J, KY, SS, E, dq, dJ, dKY, EL, EW, block=128);", "LEARN.sheet_bwd(M * b, M, b, T, J, KY, SS, E, dq, dJ, dKY, EL, EW, dE, block=128); dE = dE if dE2 is None else dE + dE2 * two; DD[..., 4 * H + 1] = ((dE[..., 0] + dE[..., 1] * tw[..., 0]).view(M, T, b) * EC[..., 3]) if evs else 0.;"),
 ("LEARN.cell_bwd(M * b * H, M, b, T, t, HS, SV, dY, cr, gs, DD, EL, block=H)", "LEARN.cell_bwd(M * b * H, M, b, T, t, HS, SV, dY, cr, gs, DD, EC, opts, block=H)", 2),
 ("DD = DD.view(M, N, 4 * H); gi = torch.bmm(tr(DD[..., :H3]), Xf); gh = torch.bmm(tr(DD[..., H:]), HS[:, :T].reshape(M, N, H)); s = DD.sum(1)", "DD = DD.view(M, N, 4 * H + 2); gi = torch.bmm(tr(DD[..., :H3]), Xf); gh = torch.bmm(tr(DD[..., H:]), HS[:, :T].reshape(M, N, H)); s = DD.sum(1); g['beat.weight'], g['beat.bias'], gh = torch.cat([torch.bmm(tr(DD[..., 4 * H:]), Xf), gh[:, H3:]], 2), s[:, 4 * H:], gh[:, :H3]"),
 ("g['cell.bias_hh_l0'] = s[:, H:]", "g['cell.bias_hh_l0'] = s[:, H:4 * H]"),
])
patch('plain_5.py', [
 ("    timed = el is not None and bool(opts & 2048)\n", "    timed = el is not None and bool(opts & 2048); ec = es = el\n"),
 ("    r, z = (a[..., :H] + b[..., :H]).sigmoid(), (a[..., H:2 * H] + b[..., H:2 * H]).sigmoid(); z = z ** el[..., None] if timed else z;", "    if timed and opts & 32768: s_ = lin(p, 'beat', torch.cat([x, st[0]], 2)).sigmoid(); ec, es = el + (1 - el) * s_[..., 0], el + (1 - el) * s_[..., 1]      # gift 32768: how much of a whole step this look counts for, for the core and for the sheets\n    r, z = (a[..., :H] + b[..., :H]).sigmoid(), (a[..., H:2 * H] + b[..., H:2 * H]).sigmoid(); z = z ** ec[..., None] if timed else z;"),
 ("keep = keep ** el if timed else keep; g = 1 - (1 - g) ** el if timed", "keep = keep ** es if timed else keep; g = 1 - (1 - g) ** es if timed"),
])
patch('t26.py', [
 ("[1291 + 2048, 1289 + 2048 + 8192, 1289 + 2048 + 4096 + 16384, 1291 + 16384, 11 + 2048 + 16384, 1289 + 2048 + 4096 + 8192 + 16384, 1803 + 2048 + 8192]", "[1291 + 2048, 1289 + 2048 + 32768, 1289 + 2048 + 4096 + 16384 + 32768, 1291 + 16384, 11 + 2048 + 32768, 1289 + 2048 + 8192 + 16384 + 32768, 1803 + 2048 + 8192]"),
 ("('bind.weight', .4)):", "('bind.weight', .4), ('beat.weight', .2), ('beat.bias', .5)):"),
])
patch('t27.py', [("z_ = OFF['bind.weight'][0]", "z_ = OFF['bind.weight'][0]")])
patch('rear.py', [("k in ('rest.key', 'rest.where') and not int(j['gifts']) & STILL", "k in ('beat.weight', 'beat.bias') and not int(j['gifts']) & EVENT or k in ('rest.key', 'rest.where') and not int(j['gifts']) & STILL")])
