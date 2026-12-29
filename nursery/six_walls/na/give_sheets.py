"""seat na, 12-30, second wall: how many sheets the joined memory has, as a switch of the program (environment SHEETS = 16 32 64 128 256; unset or 16: as ever).   python give_sheets.py [FOLDER]   reads food_gift, writes wide_gift (plain_5.py engine.py bank.cu joint.cu anyroom.py)
A brain with fewer sheets gets NEWBORN ones when it is loaded: wires thrown as at birth; every newborn sheet has two or three FEET (environment FEET = 23), each foot lands by lot on one of the five senses, and two may land on the look: then it hears the look twice, through two sets of wires, multiplied (bank.look2, bank.rest2, dial bank.two).  LOUD (2) how loud the wires of the look are, BORN (1) the dice.  As loud a standing as the mean of the grown sheets.  The reading lines are the ones all sheets share, so a newborn sheet is heard from the first day, if it foretells food.
THE OLD SELF STAYS WHOLE (environment WHOLE = 1; 0: every sheet for itself): the sixteen grown sheets are listened to among themselves as they always were (the old trust, the old sharpness: bank.old), and count TOGETHER as one voice more; the food this one voice foretold is weighed against the food every single sheet foretold, newborn or grown.  So a single sheet is heard only where it foretells better than the whole old self, and what the old self could do is kept.  HEAD (0): the head start of the old self over all single sheets together, as a logarithm; it is the second number of bank.old, and like the leanings it can be handed on from day to day.
What the push must be told of every look: J.trusted(st)  (the weights themselves; with sixteen sheets, as before, the reckoning of the food).  No push reaches the leanings and the sharpness here; they can be learnt by counting in the evening."""
import sys; from pathlib import Path
HERE = Path(__file__).resolve().parent; SRC, F9, OUT = HERE / 'food_gift', HERE.parent / 'nursery' / 'fast9', Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'wide_gift'; OUT.mkdir(exist_ok=True)
def patch(name, *ab, src=SRC):
    s = open(src / name, encoding='utf-8', newline='').read()
    for a, b, *k in ab:
        k = k[0] if k else 1
        if k == 0: continue
        assert s.count(a) == k, (name, a[:80], s.count(a)); s = s.replace(a, b)
    open(OUT / name, 'w', encoding='utf-8', newline='').write(s); print('written', OUT / name)
WIDEN = '''
import math
SHUT = -30.      # the dial of a foot that is not there
WHOLE = GB > 16 and os.environ.get('WHOLE', '1') != '0'; HEAD = float(os.environ.get('HEAD', 0)); G1 = GB + WHOLE
def newborn_sheets(n, dice, feet=None, loud=None):
    """n sheets as thrown at birth, with few feet: 2 or 3 to a sheet, each landing by lot on one of the five senses, with return (twice on the look: two sets of wires, multiplied)"""
    feet = [int(c) for c in (feet or os.environ.get('FEET', '23'))]; loud = float(loud or os.environ.get('LOUD', 2)); q = torch.Generator().manual_seed(960000 + int(dice)); c = n * CB; u = lambda *z_: (torch.rand(*z_, generator=q) * 2 - 1) * 3; ear = torch.zeros(5, n); two = torch.full((n,), SHUT)
    for j in range(n):
        k = feet[int(torch.randint(len(feet), (1,), generator=q))]; pick = torch.randint(5, (k,), generator=q); ear[pick, j] = 1.
        if int((pick == 0).sum()) > 1: two[j] = 4.
    return {'bank.look': u(c, D) * loud, 'bank.near': torch.zeros(c, D), 'bank.place': u(c, K), 'bank.lamp': u(c, 2), 'bank.sound': u(c, W), 'bank.past': u(c, 17) * .6, 'bank.rest': u(c) * .5, 'bank.ear': ear * 4 - 2, 'bank.pace': torch.stack([u(n) * .5 - .5, u(n) * .8 + .5]), 'bank.look2': u(c, D) * loud, 'bank.rest2': u(c) * .5, 'bank.two': two}
def widened(sd, dice=None):
    """a brain with fewer sheets than this program has gets newborn ones beside its own"""
    if GB == 16 or 'bank.trust' not in sd: return sd
    sd = {k: v.float() for k, v in sd.items()}; t = sd['bank.trust']; g = t.numel() - 1; n = GB - g
    if not WHOLE: sd.pop('bank.old', None)
    if 'bank.two' not in sd: sd.update({'bank.look2': torch.zeros(g * CB, D), 'bank.rest2': torch.zeros(g * CB), 'bank.two': torch.full((g,), SHUT)})
    if n <= 0: return sd
    for k, v in newborn_sheets(n, os.environ.get('BORN', 1) if dice is None else dice).items(): sd[k] = torch.cat([sd[k], v], 1 if k in ('bank.ear', 'bank.pace') else 0)
    if WHOLE and 'bank.old' not in sd: sd['bank.old'] = torch.cat([t[:1], torch.tensor([HEAD])]); t = t.clone(); t[0] = math.log(.3)      # the old sharpness goes on ruling among the grown; the first number of bank.trust is now how sharply food is weighed
    sd['bank.trust'] = torch.cat([t, t[1:].mean().expand(n)])
    if 'bank.mind' in sd: sd['bank.mind'] = torch.cat([sd['bank.mind'], torch.zeros(n * CB, H)])
    if 'bank.mear' in sd: sd['bank.mear'] = torch.cat([sd['bank.mear'], torch.full((n,), SHUT)])
    return sd
'''
patch('plain_5.py',
 ("BANK, GB, CB, PB, LAMB = 268435456, 16, 12, 192, .98", "GB = int(os.environ.get('SHEETS') or 16); BANK, CB, PB, LAMB = 268435456, 12, GB * 12, .98"),
 ("tr_ = (-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2);", "tr_, own_ = as_one(p, Lr, Fe_) if food_ and WHOLE else ((-p['bank.trust'][:, None, :1].exp() * (Fe_ if food_ else Lr) + p['bank.trust'][:, None, 1:]).softmax(2), None);"),
 ("if food_ else None; bank_ = [stay_, Lr,", "if food_ else None; qg_ = torch.cat([qg_, torch.einsum('mng,mngkq->mnkq', own_, qg_[:, :, :16])[:, :, None]], 2) if own_ is not None else qg_; bank_ = [stay_, Lr,"),
 ("Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:2 * GB], Lr[..., 2 * GB:].view(M, n, GB, A)) if food_ and Lr.shape[-1] > GB else (Lr[..., :GB], torch.zeros_like(Lr[..., :GB]), torch.zeros(M, n, GB, A, device=Lr.device, dtype=Lr.dtype));", "Lr, Fe_, Pd_ = (Lr[..., :GB], Lr[..., GB:GB + G1], Lr[..., GB + G1:GB + G1 + G1 * A].view(M, n, G1, A)) if food_ and Lr.shape[-1] > GB else (Lr[..., :GB], torch.zeros(M, n, G1, device=Lr.device, dtype=Lr.dtype), torch.zeros(M, n, G1, A, device=Lr.device, dtype=Lr.dtype));"),
 ("(alone_ + o[:, :, None, :, 1]).flatten(2)], 2)", "(alone_ + o[:, :, None, :, 1]).flatten(2), *((tr_,) if GB > 16 else ())], 2)"),
 ("z(GB * (2 + A) if opts & FOOD else GB)", "z(GB + G1 + G1 * A + GB * (GB > 16) if opts & FOOD else GB)"),
 ("def load(files): sd = [torch.load(f, weights_only=True, map_location='cpu') for f in files];", WIDEN.strip('\n') + '''
def as_one(p, Lr, Fe):
    """the old self as one voice: how much every sheet is heard, and how the grown share their voice among themselves.  The last place of Fe is the reckoning of the whole old self"""
    ln = p['bank.trust'][:, None, 1:]; s = p['bank.trust'][:, None, :1].exp(); own = (-p['bank.old'][:, None, :1].exp() * Lr[..., :16] + ln[..., :16]).softmax(2); z = torch.cat([ln - s * Fe[..., :GB], ln.logsumexp(2, keepdim=True) + p['bank.old'][:, None, 1:] - s * Fe[..., GB:]], 2).softmax(2); return torch.cat([z[..., :16] + z[..., GB:] * own, z[..., 16:GB]], 2).detach(), own.detach()
def trusted(st): return st[5][..., -GB:] if GB > 16 else st[5][..., GB:2 * GB]      # what the push must be told of a look: with more than sixteen sheets how much each was heard, else what each has missed of the food
def wide_state(st):
    """a life begun with fewer sheets goes on with more: the new ones have written nothing yet"""
    m, n, g = st[4].shape[:3]
    if g >= GB: return st
    z = lambda *s: torch.zeros(m, n, *s, device=st[4].device, dtype=st[4].dtype); o = st[5]; f = o.shape[-1] > g; return (*st[:4], torch.cat([st[4], z(GB - g, Q, CB)], 2), torch.cat([o[..., :g], z(GB - g + G1 + G1 * A + GB)], 2), *st[6:])''' + "\ndef load(files): sd = [widened(torch.load(f, weights_only=True, map_location='cpu')) for f in files];"),
 ("            if opts & MIND: u_ =", "            if 'bank.two' in p: u_ = u_ * (1 + p['bank.two'].sigmoid()[..., None].expand(M, GB, CB).reshape(M, 1, PB) * (torch.tanh(ein(thing, p['bank.look2']) if thing is not None else p['bank.rest2'][:, None]) - 1))      # a second foot on the look\n            if opts & MIND: u_ ="))
patch('engine.py',
 ("BANK, GB, CB, PB = 268435456, 16, 12, 192", "GB = int(os.environ.get('SHEETS') or 16); assert GB in (16, 32, 64, 128); BANK, CB, PB = 268435456, 12, GB * 12; FEET2 = GB > 16"),
 ("('bank.mind', (PB, H)), ('bank.mear', (GB,))]", "('bank.mind', (PB, H)), ('bank.mear', (GB,))] + ([('bank.look2', (PB, D)), ('bank.rest2', (PB,)), ('bank.two', (GB,)), ('bank.old', (2,))] if FEET2 else [])"),
 ("FT.append(st[5]", "FT.append(st[5]", 0),
 ("def load(files): return torch.stack([one(torch.load(f, weights_only=True, map_location='cpu')) for f in files]).to(DEV)", WIDEN.strip('\n') + "\ndef load(files): return torch.stack([one(widened(torch.load(f, weights_only=True, map_location='cpu'))) for f in files]).to(DEV)"),
 ("(HERE / 'bank.cu').read_text(), (f'-DTK={tk}',)", "(HERE / 'bank.cu').read_text(), (f'-DTK={tk}', f'-DGB={GB}') + (('-DGIVEN',) if GB > 16 else ())"),
 ("(HERE / 'joint.cu').read_text(), (f'-DTK={tk}',)", "(HERE / 'joint.cu').read_text(), (f'-DTK={tk}', f'-DGB={GB}') + (('-DTWOFEET',) if FEET2 else ())"),
 ("for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'ear')] +", "for k in ('look', 'near', 'place', 'lamp', 'sound', 'past', 'rest', 'ear') + (('look2', 'rest2', 'two') if FEET2 else ())] +"),
 ("            if oldj: UB, CJ =", "            assert not (oldj and FEET2), 'the sixth ear and more sheets do not know each other yet'\n            if oldj: UB, CJ ="),
 ("KB, JB, dd, block=PB)", "KB, JB, dd, block=192)"),
 ("GJ = e(M, b, PB, 51);", "GJ = e(M, b, PB, 61 if FEET2 else 51);"),
 ("dKB, dJB, GJ, block=PB)", "dKB, dJB, GJ, block=192)"),
 ("gj = ears_push(p, GJ.sum(1), stil, pa); del GJ", "GJ = GJ.sum(1); gj = ears_push(p, GJ[..., :51], stil, pa); s2_ = p['bank.two'].sigmoid() if FEET2 else None; gj.update({'bank.look2': GJ[..., 51:59], 'bank.rest2': torch.zeros_like(p['bank.rest2']) if stil is None else GJ[..., 59], 'bank.two': GJ[..., 60].view(M, GB, PB // GB).sum(2) * s2_ * (1 - s2_)} if FEET2 else {}); del GJ"),
 ("nb_ = (M * b + 7) // 8 * 128;", "nb_ = (M * b + 128 // GB - 1) // (128 // GB) * 128;"),
 ("    assert opts is None or not bool((opts < 0).any()), 'life.cu does not know the gift FOOD';", "    assert opts is None or not bool((opts < 0).any()), 'life.cu does not know the gift FOOD'; assert GB == 16, 'life.cu knows sixteen sheets';"))
patch('bank.cu',
 ("#define GB 16\n", "#ifndef GB\n#define GB 16\n#endif\n"), ("#define PB 192\n", "#define PB (GB * CB)\n"), ("#define JB 206\n", "#define JB (PB + 14)\n"), ("#define LIV 8\n", "#define LIV (128 / GB)\n"),
 ("if (opts[m] >= 0) LR[row * GB + g] = R; SL[l][g] = pr - sh * LR[row * GB + g];", "\n#ifdef GIVEN      // how much every sheet was heard is told by the life as it was lived; nothing is pushed through it\n      SL[l][g] = LR[row * GB + g];\n#else\n      if (opts[m] >= 0) LR[row * GB + g] = R; SL[l][g] = pr - sh * LR[row * GB + g];\n#endif\n     "),
 ("for (int h = 0; h < GB; h++) mx = fmaxf(mx, SL[l][h]); for (int h = 0; h < GB; h++) { w[h] = expf(SL[l][h] - mx); sm += w[h]; }", "\n#ifdef GIVEN\n    for (int h = 0; h < GB; h++) w[h] = SL[l][h]; sm = 1.f;\n#else\n    for (int h = 0; h < GB; h++) mx = fmaxf(mx, SL[l][h]); for (int h = 0; h < GB; h++) { w[h] = expf(SL[l][h] - mx); sm += w[h]; }\n#endif\n   "),
 ("for (int h = 0; h < GB; h++) mx = fmaxf(mx, pr[h] - sh * lr[h]); for (int h = 0; h < GB; h++) sm += expf(pr[h] - sh * lr[h] - mx); wg = expf(pr[g] - sh * lr[g] - mx) / sm;", "\n#ifdef GIVEN\n      wg = lr[g];\n#else\n      for (int h = 0; h < GB; h++) mx = fmaxf(mx, pr[h] - sh * lr[h]); for (int h = 0; h < GB; h++) sm += expf(pr[h] - sh * lr[h] - mx); wg = expf(pr[g] - sh * lr[g] - mx) / sm;\n#endif\n     "),
 ("dW[row * 2 * GB + g] = da; dW[row * 2 * GB + GB + g] = -sh * LR[row * GB + g] * da;", "\n#ifdef GIVEN\n    da = 0.f;\n#endif\n    dW[row * 2 * GB + g] = da; dW[row * 2 * GB + GB + g] = -sh * LR[row * GB + g] * da;"))
patch('joint.cu',
 ("#define GB 16\n", "#ifndef GB\n#define GB 16\n#endif\n"), ("#define PB 192\n", "#define PB (GB * CB)\n#define BL 192      // cells a block reckons: sixteen sheets\n#define NG (PB / BL)\n#ifdef TWOFEET      // a second foot on the look: wires look2 (8), rest2 (1), dial two\n#define MORE , const float *look2, const float *rest2, const float *two\n#define MORE_ , look2, rest2, two\n#define OUT 61\n#else\n#define MORE\n#define MORE_\n#define OUT 51\n#endif\n"), ("#define JB 206\n", "#define JB (PB + 14)\n"),
 ("struct Cell { const float *wl, *wn, *wm, *ws, *wf; float o0,", "struct Cell { const float *wl, *wn, *wm, *ws, *wf, *w2; float o5, r2, o0,"),
 ("const float* rest, const float* ear, const float* stil, const float* on5) {", "const float* rest, const float* ear MORE, const float* stil, const float* on5) {"),
 ("fp[k] = 1.f + o1 * (tp[k] - 1.f); } } };", "fp[k] = 1.f + o1 * (tp[k] - 1.f); }\n#ifdef TWOFEET\n    w2 = look2 + c * D; r2 = rest2[c]; o5 = sig(two[(size_t)m * GB + g]);\n#endif\n  } };"),
 ("struct Heard { float tl[TK], fl[TK],", "struct Heard { float t2[TK], f2[TK], tl[TK], fl[TK],"),
 ("fl[k] = 1.f + c.o0 * (tl[k] - 1.f); pr[k] = fl[k] * c.fp[k] * base; }", "fl[k] = 1.f + c.o0 * (tl[k] - 1.f); f2[k] = 1.f; t2[k] = 1.f;\n#ifdef TWOFEET\n      { float y = 0.f; for (int d = 0; d < D; d++) y += x[k * D + d] * c.w2[d]; t2[k] = tanhf(y); f2[k] = 1.f + c.o5 * (t2[k] - 1.f); }\n#endif\n      pr[k] = fl[k] * f2[k] * c.fp[k] * base; }"),
 ("fl[TK - 1] = 1.f + c.o0 * (tl[TK - 1] - 1.f); pr[TK - 1] = fl[TK - 1] * base * c.st; } } };", "fl[TK - 1] = 1.f + c.o0 * (tl[TK - 1] - 1.f); f2[TK - 1] = 1.f; t2[TK - 1] = 1.f;\n#ifdef TWOFEET\n      t2[TK - 1] = tanhf(c.r2); f2[TK - 1] = 1.f + c.o5 * (t2[TK - 1] - 1.f);\n#endif\n      pr[TK - 1] = fl[TK - 1] * f2[TK - 1] * base * c.st; } } };"),
 ("const float *rest, const float *ear, const float *stil, const float *on5\n", "const float *rest, const float *ear MORE, const float *stil, const float *on5\n"),
 ("Cell c(m, i, look, near, place, lamp, sound, past, rest, ear, stil, on5);", "Cell c(m, i, look, near, place, lamp, sound, past, rest, ear MORE_, stil, on5);", 2),
 ("  __shared__ float SQ[2][TK][PB]; int id = blockIdx.x, i = threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b, g = i / CB * CB;", "  __shared__ float SQ[2][TK][BL]; int id = blockIdx.x / NG, u = threadIdx.x, i = blockIdx.x % NG * BL + u; if (id >= M * b) return; int m = id / b, life = id % b, g = u / CB * CB;"),
 ("S[k][i] = h.pr[k] * h.pr[k];\n    __syncthreads();\n    float s = 0.f, any", "S[k][u] = h.pr[k] * h.pr[k];\n    __syncthreads();\n    float s = 0.f, any"),
 ("  __shared__ float SP[TK][PB]; __shared__ float SD[TK][PB]; int id = blockIdx.x, i = threadIdx.x; if (id >= M * b) return; int m = id / b, life = id % b, g = i / CB * CB;", "  __shared__ float SP[TK][BL]; __shared__ float SD[TK][BL]; int id = blockIdx.x / NG, v_ = threadIdx.x, i = blockIdx.x % NG * BL + v_; if (id >= M * b) return; int m = id / b, life = id % b, g = v_ / CB * CB; float g2[D], gr2 = 0.f, e5 = 0.f; for (int d = 0; d < D; d++) g2[d] = 0.f;"),
 ("SP[k][i] = h.pr[k] * h.pr[k];", "SP[k][v_] = h.pr[k] * h.pr[k];"), ("SD[k][i] = u[k] * d[k];", "SD[k][v_] = u[k] * d[k];"),
 ("float w = v * h.fl[k], y = v * fp * h.base, z =", "float w = v * h.fl[k] * h.f2[k], y0 = v * fp * h.base, y = y0 * h.f2[k], z ="),
 ("za += z; if (k == K) gr += z;", "za += z;\n#ifdef TWOFEET\n      { float y2 = y0 * h.fl[k], z2 = y2 * c.o5 * (1.f - h.t2[k] * h.t2[k]); e5 += y2 * (h.t2[k] - 1.f); if (k == K) gr2 += z2; else for (int j = 0; j < D; j++) g2[j] += z2 * x[k * D + j]; }\n#endif\n      if (k == K) gr += z;"),
 ("  float* o = G + ((size_t)id * PB + i) * 51;", "  float* o = G + ((size_t)id * PB + i) * OUT;\n#ifdef TWOFEET\n  for (int j = 0; j < D; j++) o[51 + j] = g2[j]; o[59] = gr2; o[60] = e5;\n#endif\n "), src=F9)
patch('anyroom.py', ("FT.append(st[5][..., J.GB:2 * J.GB].float())", "FT.append(J.trusted(st).float())"))
