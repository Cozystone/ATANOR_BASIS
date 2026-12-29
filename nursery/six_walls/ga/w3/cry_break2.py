"""cry_break2.py (ga, 12-30 05:24) : all the breaks of seat speech's mouth (mouth/voice6.py, mouth/cry.py: read, not changed) side by side in one run.   processor only
   Every block: B lives that are heard and B yoked ones (the same things at the same moments, whatever they do).
   plain | no belly | no empty hand | no loudness | no lately (called, touched) | only 'always 1' | five numbers of noise in place of the five feelings | whoever listens comes 5 looks late | 10 looks late
   python cry_break2.py home LIVES_A_BLOCK LOOKS SEED TAG"""
import os, sys, types; E = os.environ; E['CUDA_VISIBLE_DEVICES'] = '-1'; ME = 'WORK/mouth/'; OUT_ = 'WORK/ga_wall3'; sys.path.insert(0, ME); WHERE, B, T, SEED, TAG = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; sys.stdout.reconfigure(encoding='utf-8')
BLOCKS = [('plain', [], 0, 0), ('no belly', [1], 0, 0), ('no empty hand', [2], 0, 0), ('no loudness', [3], 0, 0), ('no lately', [4, 5], 0, 0), ("only 'always 1'", [1, 2, 3, 4, 5], 0, 0), ('five of noise', [], 1, 0), ('comes 5 late', [], 0, 5), ('comes 10 late', [], 0, 10)]; C = len(BLOCKS); E['GROUPS'] = 'heard,yoked'
src = open(ME + 'voice6.py', encoding='utf-8').read(); cry = open(ME + 'cry.py', encoding='utf-8').read()
def rep(s, a, b): assert s.count(a) == 1, (a, s.count(a)); return s.replace(a, b)
src = rep(src, 'V = (fv * s.ph).sum(1)\n', 'f, fv = s.other(f, fv, g); V = (fv * s.ph).sum(1)\n'); m = types.ModuleType('voice6'); exec(compile(src, 'voice6', 'exec'), m.__dict__); import torch; torch.set_num_threads(int(E.get('THREADS', 5)))
blk = lambda n: torch.arange(n) % (n // 2) // B      # which block a life is of
def other(s, f, fv, g):
    if not hasattr(s, 'mask'):
        s.mask = torch.ones(s.n, 6); s.noisy = torch.zeros(s.n, dtype=torch.bool); s.wave = torch.zeros(s.n, 6); s.gw = torch.Generator().manual_seed(SEED + 77)
        for b, (_, off, noise, _) in enumerate(BLOCKS): r = blk(s.n) == b; s.noisy[r] = bool(noise); s.mask[r.nonzero(), torch.tensor(off, dtype=torch.long)[None]] = 0. if off else 1.
    s.wave = .95 * s.wave + .31 * torch.randn(s.n, 6, generator=s.gw); w = s.wave.clone(); w[:, 0] = 1.; q = s.noisy[:, None]; fv = torch.where(q, w, fv) * s.mask; return torch.where(q[:, None], w[:, None], f) * s.mask[:, None], fv
m.Voice.other = other; sys.modules['voice6'] = m; LATE = []
def late(v, y, held):
    n = len(v); LATE.append((v.clone() * held.float()[:, None], y.clone())); del LATE[:-12]; vl, yl = v.clone(), y.clone()
    for b, (_, _, _, d) in enumerate(BLOCKS):
        if d: r = (blk(n) == b) & held; vl[r], yl[r] = (LATE[-1 - d][0][r], LATE[-1 - d][1][r]) if len(LATE) > d else (torch.zeros_like(vl[r]), yl[r])
    return vl, yl
cry = rep(cry, 'vl, yl = v.clone(), y.clone()\n', 'vl, yl = late(v, y, w.held)\n')
cry = rep(cry, "return {G: (round(float(a[0][r].sum() / a[1][r].sum().clamp(min=1)), 3) if a is not None else None) for G, r in row.items()}", "return {G: [(round(float(a[0][r][b * B_: (b + 1) * B_].sum() / a[1][r][b * B_: (b + 1) * B_].sum().clamp(min=1)), 3) if a is not None else None) for b in range(C_)] for G, r in row.items()}")
cry = rep(cry, "    if (t + 1) % BIN == 0:\n", "    if (t + 1) % BIN == 0:\n        LAST.clear(); LAST.update({k_2: (a_2[0].clone(), a_2[1].clone()) for k_2, a_2 in ACC.items()})\n")
cry = rep(cry, "gain = w.step(vl, yl.flatten(1)) if TWO else w.step(vl[:, 0], yl[:, 0]); ", "gain = w.step(vl, yl.flatten(1)) if TWO else w.step(vl[:, 0], yl[:, 0]); GOT[0] += (held & (w.got >= 0)).float(); GOT[1] += gain; ")      # how often something was brought in arms, and what the belly had of the whole life
cry = cry.replace("os.path.join(HERE, f'cry_{WHERE}_{SEED}.json')", "os.path.join(OUT_, f'cry2_{WHERE}_{SEED}_{TAG_}.json')").replace("os.path.join(HERE, f'cry_{WHERE}_{SEED}.pt')", "os.path.join(OUT_, f'cry2_{WHERE}_{SEED}_{TAG_}.pt')"); assert 'CRYTAG' not in E
E['CRYTAG'] = ''; sys.argv = [ME + 'cry.py', WHERE, str(B * C), str(T), str(SEED)]; G = dict(__name__='__main__', __file__=ME + 'cry.py', late=late, B_=B, C_=C, LAST={}, GOT=torch.zeros(2, 2 * B * C), OUT_=OUT_, TAG_=TAG); print('blocks:', ' | '.join(b[0] for b in BLOCKS), flush=True); exec(compile(cry, ME + 'cry.py', 'exec'), G)
th, L, N = G['m_'].th, G['LAST'], B * C; one = lambda k: (L[k][0] / L[k][1].clamp(min=1), L[k][1] > 0); hu, fu = one('in arms, belly under .4'), one('in arms, belly over .7'); al = one('calls a look in arms')
print(f'\n{TAG}: the last {T // 12} of {T} looks, {B} pairs a block | calls a look in arms: heard, yoked; in how many pairs the heard one calls more | hungry | full | the six numbers: heard ; yoked')
for b, (name, *_) in enumerate(BLOCKS):
    r = slice(b * B, (b + 1) * B); y = slice(N + b * B, N + (b + 1) * B); s = lambda k: (float(L[k][0][r].sum() / L[k][1][r].sum().clamp(min=1)), float(L[k][0][y].sum() / L[k][1][y].sum().clamp(min=1))); ok = al[1][r] & al[1][y]; more = (al[0][r] > al[0][y])[ok]
    gt = G['GOT']; print(f"  {name:18s} brought {float(gt[0][r].mean()):.0f} {float(gt[0][y].mean()):.0f} times in the whole life | {'%.3f %.3f' % s('calls a look in arms')}  more in {int(more.sum()):2d} of {int(ok.sum())} | hungry {'%.3f %.3f' % s('in arms, belly under .4')} | full {'%.3f %.3f' % s('in arms, belly over .7')} | belly {'%.2f %.2f' % s('belly in arms')} | first call names the food {'%.2f %.2f' % s('first call names the food')} | {' '.join('%.1f' % float(x) for x in th[r].mean(0))} ; {' '.join('%.1f' % float(x) for x in th[y].mean(0))}")
