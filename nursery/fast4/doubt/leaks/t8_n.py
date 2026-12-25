# room N by ripening time: the food clock's middle error behind the pooled one, and why the exam form is easier than the lived one.  Room A: how many lives never move.
from kit import *
import time
t0 = time.time(); bs = list(range(4271, 4287)); th, op = brains(bs); n = 900
def lives_(p, flags, seed=91, xs=0): gap, T = PACES[p]; return livex(th, rooms([{'N': n}] * 16), seed, flags=flags | GREEDY | RECORD | TIMING, gap=gap, T=T, opts=op, xs=xs)
def per(z):
    ph, V, mk, dt = z['LP'], z['V'].long(), z['mk'], z['DT']; M, T, _ = ph.shape; al = (mk & 1) > 0; d = (ph[:, 1:] - ph[:, :-1]) / dt[:, :-1]; d = torch.where(al[:, 1:] & (d > 1e-3), d, float('nan')); m = (1 / d.nanmedian(1).values).round(); return m      # ripening time of each life
def errs(z):
    ph, V, mk = z['LP'], z['V'].long(), z['mk']; M, T, _ = ph.shape; al = (mk & 1) > 0; tc, late = (V & 1 > 0) & al, (V & 2) > 0; first = torch.full((M, n), -1., device=DEV); nan = torch.tensor(float('nan'), device=DEV); rec = torch.full((M, T, n), float('nan'), device=DEV)
    for t in range(T): p = ph[:, t]; first = torch.where((first < 0) & tc[:, t], p, first); ate = tc[:, t] & (p >= 1 - 3e-4); rec[:, t] = torch.where(ate & late[:, t], first, nan); first = torch.where(ate, torch.full_like(first, -1.), first)
    return (rec - 1).abs(), rec
print('exam form, belly held: middle error of the first touch by ripening time, mean of 16 infants (se), [infants within .12], share of the meals')
for p in PACES:
    z = lives_(p, HID); m = per(z); e, rec = errs(z); s = f'  {p}: pooled {float(e.view(16, -1).nanmedian(1).values.mean()):.3f}'; tot = (~e.isnan()).sum()
    for q in (5, 8, 11, 14, 17): w = (m == q)[:, None]; v = torch.where(w, e, float('nan')).reshape(16, -1).nanmedian(1).values.cpu(); mid = torch.where(w, rec, float('nan')).reshape(16, -1).nanmedian(1).values.cpu(); s += f' | {q} s {float(v.nanmean()):.3f} ({float(v.std() / 4):.3f}) [{int((v <= .12).sum())}] x{float(mid.mean()):.2f} {float(((~e.isnan()) & w).sum() / tot):.0%}'
    print(s, flush=True); del z
print('right answers at one look a second by ripening time (share of the questions)')
for nm, fl, S in (('exam form', HID, (5, 8, 11, 14, 17)), ('lived form', 0, (3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18))):
    z = lives_('1', fl, 92); m = per(z); E_ = z['end'].view(16, n, 8); s = f'  {nm}: all {float((E_[..., 0].sum(1) / E_[..., 1].sum(1)).mean()):.3f}'
    for q in S: w = m == q; r = ((E_[..., 0] * w).sum(1) / (E_[..., 1] * w).sum(1)).cpu(); s += f' | {q} s {float(r.mean()):.3f} ({float(r.std() / 4):.3f}) {float((E_[..., 1] * w).sum() / E_[..., 1].sum()):.0%}'
    print(s, flush=True); del z
print('room A, one look a second: share of lives in which the hidden state never moves after the 20th second, and right answers there and in the others; 16 infants, se over infants')
form = torch.tensor([[0 | 8 << 8, 0 | (1 << KINDS.index('K')) << 8, 8 | 50 << 8, 0 | 0 << 8 | 10 << 16]] * 16, dtype=torch.int32, device=DEV)
for nm, fl, fm in (('exam form', HID | GREEDY, None), ('lived form, plain', GREEDY, None), ('lived as reared', GREEDY, form)):
    z = livex(th, rooms([{'A': 1500}] * 16), 401, flags=fl | RECORD, form=fm, opts=op, gap=1., T=64); st = z['EX']; still = (st[:, 21:] == st[:, 20:21]).all(1); ok, pr = (z['mk'] & 2) > 0, ((z['mk'] & 4) > 0) & ((z['mk'] & 1) > 0); f = lambda w: ((ok & pr & w[:, None]).sum((1, 2)) / (pr & w[:, None]).sum((1, 2))).cpu(); a, b, c = f(still), f(~still), f(torch.ones_like(still)); q = still.float().mean(1).cpu(); sd = lambda v: float(v.std() / 4)
    print(f'  {nm:20s} never moves {float(q.mean()):.3f} ({sd(q):.3f}); right {float(c.mean()):.3f}; there {float(a.mean()):.3f} ({sd(a):.3f}), in the others {float(b.mean()):.3f} ({sd(b):.3f})', flush=True); del z
print(f'{time.time() - t0:.0f} s, most memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB')
