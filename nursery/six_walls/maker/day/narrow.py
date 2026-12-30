"""seat maker, 12-30 11:45: AN EYE THAT SEES ONE THING SHARP AT A TIME: WHAT IS IT WORTH?  Lines written before: narrow_lines.txt.
   python narrow.py FILE[:copies] ..      LIVES=192 DICE=31 BLURS=12,8,6,4      (processor, the engine the newer brains were taught in)"""
import sys, os, math, time; HERE_ = 'WORK/'; ARG = sys.argv[1:]; sys.path[:0] = [HERE_ + 'nursery/fast9', HERE_ + 'nursery', HERE_ + 'nursery/gates', HERE_ + 'nursery/body', HERE_ + 'maker/day']; sys.path.append(HERE_ + 'na_check'); sys.path.insert(0, HERE_ + 'maker/eye'); os.environ['FOOD'] = '1'; os.environ['TRUE'] = '1'; os.environ['CPU'] = '1'
import torch, numpy as np, gift; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 3))); t0 = time.time(); n, DICE = int(os.environ.get('LIVES', 192)), int(os.environ.get('DICE', 31)); D_ = {'__name__': 'x'}; exec(compile(open(HERE_ + 'maker/day/exam_day.py', encoding='utf-8').read(), 'exam_day', 'exec'), D_); J, I, Td, stack = (D_[k] for k in ('J', 'I', 'Td', 'stack')); OP, K, A = gift.OP, 3, 4; F = torch.nn.functional; import eye as Ey
P, names = [], []
for x in ARG: f, *c = x.split(':'); q = stack([f]); c = [int(v) for v in c[0].split(',')] if c else range(len(q['where'])); P.append({k: v[list(c)] for k, v in q.items()}); names += [f.split('/')[-1][:-3] + f':{j}' for j in c]
P = {k: torch.cat([q[k] for q in P]) for k in P[0]}; P['bank.trust'][:, 0] = math.log(.3); M = len(names); f2 = lambda x: ' '.join(f'{float(y):.2f}' for y in x); f3 = lambda x: ' '.join(f'{float(y):.3f}' for y in x)
# the tables of diary 29 through the taught eye, sharp and brought down
d = np.load(HERE_ + 'maker/hand/diary_pieces_body_g5_29.npz'); pc, near, nb = d['piece'], d['near'], d['nb']; T_, N_ = nb.shape; on = np.arange(3)[None, None] < nb[:, :, None]; e = Ey.Eye(); e.load_state_dict(torch.load(Ey.HERE + 'eye_3.pt', weights_only=True, map_location='cpu')); e.eval()
@torch.no_grad()
def code(px):
    out = []
    for x in torch.from_numpy(pc.reshape(-1, 24, 24, 3)).split(6000):
        y = Ey.pic(x)
        if px < 24: y = F.interpolate(F.interpolate(y, (px, px), mode='area'), (24, 24), mode='bilinear', align_corners=False)
        out.append(e(y))
    z = torch.cat(out).view(T_, N_, 3, 8) * torch.from_numpy(on)[..., None]; return torch.cat([z[:64], z[64:128]], 1)
BL = [int(x) for x in os.environ.get('BLURS', '12,8,6,4').split(',')]; SH = code(24); BB = {b: code(b) for b in BL}; q = torch.from_numpy(np.where(on, near, -1)); Q = torch.cat([q[:64], q[64:128]], 1)
old = np.load(HERE_ + 'maker/hand/looks29_by_eye.npz')['tables, same = same thread']; old = torch.from_numpy(np.concatenate([old[:64], old[64:128]], 1).astype(np.float32)); m_ = SH.abs().sum(3) > 0; print('brains', names, 'lives', n, 'dice', DICE, '| tables', SH.shape[1], '| my looks against those the table was read with:', round(float((SH * old).sum(3)[m_].mean()), 4), flush=True)
def who(z):      # a look now, against the sharp looks of the three the last time each was seen
    ok, tot = 0, 0; lastz = torch.zeros(SH.shape[1], 3, 8); had = torch.zeros(SH.shape[1], 3, dtype=torch.bool)
    for t in range(64):
        for j in range(3): k = Q[t, :, j]; m = (k >= 0) & had.all(1); c = (z[t, :, j, None] * lastz).sum(2).argmax(1); ok += int((m & (c == k)).sum()); tot += int(m.sum())
        for j in range(3): k = Q[t, :, j]; m = k >= 0; i = m.nonzero()[:, 0]; lastz[i, k[i]] = SH[t, i, j]; had[i, k[i]] = True
    return ok / tot
print(f'0  who is who (guess .33): sharp {who(SH):.3f} | ' + ' '.join(f'{b} dots {who(BB[b]):.3f}' for b in BL) + f'   {time.time() - t0:.0f} s', flush=True)
def bank(b):
    L = torch.cat([SH, BB[b]], 3); n_ = (L.abs().sum(3) > 0).sum(2, keepdim=True); j = torch.arange(3).view(1, 1, 3); r = torch.where(j < n_, n_ - 1 - j, j); return torch.cat([L, L.gather(2, r[..., None].expand_as(L))], 1), torch.cat([Q, Q.gather(2, r)], 1)
@torch.no_grad()
def lives(way, b, G=4, cut=False, share=None, kept=False, visits=3):      # way: sharp ; blur ; brain ; lot (as many glances as share says, the eye anywhere)
    N = M * n; g = torch.Generator().manual_seed(DICE); g2 = torch.Generator().manual_seed(DICE + 1); Rm = type('X', (I.WORLDS['상'],), dict(BANK=bank(b))); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17); ix = torch.arange(N); store = None; eats = torch.zeros(M); R = []; three = torch.full((N,), 3); quarter = torch.full((M, n), .25); GL = torch.zeros(M, G + 1)
    pick = lambda new, old_, m: tuple(torch.where(m.view(M, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, old_))
    for v in range(visits):
        w = Rm(N, g, True); w.floor, w.harm = .2, 1.; w.store = store.clone() if v else w.store; c, l = torch.zeros(N, 3), torch.zeros(N, 3); fix = torch.full((N,), -1)
        for t in range(64):
            w.sense(); both, near_ = w.look.clone(), w.near.clone(); sh, bb = both[..., :8], both[..., 8:]; there = sh.abs().sum(2) > 0
            if cut: st, felt = J.fresh(M, n, opts=OP), felt * 0
            beat = lambda look, felt_, st_, el=None: (lambda o: (o[0].reshape(N, A), o[3]))(J.beat(P, W(look), W(w.store), W(w.lamp), W(w.sound), W(felt_), st_, OP, el))
            if way in ('sharp', 'blur'): look = sh if way == 'sharp' else bb; lg, st = beat(look, felt, st); a = lg.argmax(1); ng = torch.ones(N, dtype=torch.long)
            else:
                busy, a, ng, look, seen = torch.ones(N, dtype=torch.bool), torch.full((N,), K), torch.ones(N, dtype=torch.long), bb.clone(), torch.zeros(N, 3, dtype=torch.bool); want = 1 + torch.multinomial(share, N, True, generator=g2) if way == 'lot' else None
                for j in range(G):
                    now = F.one_hot(fix.clamp(min=0), 3).bool() & (fix >= 0)[:, None]; seen = seen | now if kept else now; lk = torch.where(seen[..., None], sh, bb); lg, s2 = beat(lk, felt if j == 0 else rest_, st, None if j == 0 else quarter); st = pick(s2, st, busy); look = torch.where(busy[:, None, None], lk, look); p = lg.argmax(1); rest_ = J.felt_of(lk, three, three, torch.zeros(N), torch.ones(N))
                    done = (p == K) | (p == fix) | (j == G - 1) if way == 'brain' else want <= j + 1
                    a = torch.where(busy & done, p, a); ng = torch.where(busy, torch.full_like(ng, j + 1), ng); go_on = busy & ~done; fix = torch.where(go_on, p if way == 'brain' else torch.where(there, torch.rand(N, 3, generator=g2), -1.).argmax(1), fix); busy = go_on
                    if not busy.any(): break
            GL += torch.stack([W((ng == j).float()).sum(1) for j in range(G + 1)], 1); k = near_[ix, a.clamp(max=2)]; go = (a < K) & (k >= 0); k = k.clamp(min=0); R.append(torch.stack([go.float(), ng.float(), c[ix, k], l[ix, k], (ix // n).float(), (w.v[ix, a.clamp(max=2)] > 0).float()], 1))
            r, e_, *_ = w.step(a); h, sv = w.met, w.savour.float(); eats += W((sv > 0).float()).sum(1); m = h >= 0; c[ix[m], h[m]] += 1; l[ix[m], h[m]] = torch.sign(sv[m] - 1e-3); felt = w.true(J.felt_of(look, e_, a, sv, w.alive.float()), look, e_, a); fix = torch.where(e_ < K, e_, torch.where(a < K, a, fix))
        store = w.store.clone()
    R = torch.cat(R); R = R[R[:, 0] > 0]; gl = lambda b_, m: float(R[(R[:, 4] == b_) & m, 1].mean()); return eats / (n * 64 * visits), GL / GL.sum(1, keepdim=True), [(gl(b_, R[:, 2] == 0), gl(b_, (R[:, 2] > 0) & (R[:, 3] > 0)), gl(b_, (R[:, 2] > 0) & (R[:, 3] <= 0))) for b_ in range(M)]
sharp = lives('sharp', BL[0])[0]; print(f'all sharp (as now): eats {f3(sharp)} mean {float(sharp.mean()):.3f}   {time.time() - t0:.0f} s', flush=True)
for b in sorted(BL, key=lambda x: (x != 8, -x)):
    blur = lives('blur', b)[0]; loss = sharp - blur; print(f'--- {b} dots a side\n1  all blurred: eats {f3(blur)} mean {float(blur.mean()):.3f} | LOST {f3(loss)} mean {float(loss.mean()):.3f}   {time.time() - t0:.0f} s', flush=True)
    br, gl, dw = lives('brain', b); print(f'2  the brain chooses where to look: eats {f3(br)} mean {float(br.mean()):.3f} | of the loss got back {f2((br - blur) / loss)} mean {float((br - blur).mean() / loss.mean()):.2f} | glances a look: 1 2 3 4: {f2(gl.mean(0)[1:])}   {time.time() - t0:.0f} s', flush=True)
    lo = lives('lot', b, share=gl.mean(0)[1:])[0]; print(f'3  as many glances, the eye goes by lot: eats {f3(lo)} mean {float(lo.mean()):.3f} | the brain above the lot {f3(br - lo)} , as a share of the loss {f2((br - lo) / loss)}   {time.time() - t0:.0f} s', flush=True)
    print(f'4  glances before the hand leaves: for a thing never touched {f2(x[0] for x in dw)} | one whose last touch fed {f2(x[1] for x in dw)} | one whose last touch did not {f2(x[2] for x in dw)} | new / fed {f2(x[0] / x[1] for x in dw)}', flush=True)
    if b == 8:
        cu, gc, dc = lives('brain', b, cut=True); print(f'   with the memory cut at every look: eats {f3(cu)} | glances: never touched {f2(x[0] for x in dc)} | fed {f2(x[1] for x in dc)} | new / fed {f2(x[0] / x[1] for x in dc)}   {time.time() - t0:.0f} s', flush=True)
        ke, gk, dk = lives('brain', b, kept=True); print(f'   what was seen sharp stays sharp within the look: eats {f3(ke)} mean {float(ke.mean()):.3f} | got back {f2((ke - blur) / loss)} | glances {f2(gk.mean(0)[1:])} | new / fed {f2(x[0] / x[1] for x in dk)}   {time.time() - t0:.0f} s', flush=True)
