"""seat maker, 12-30 09:45: how well does a brain live at tables it never saw (table_day.py, exam form, nobody speaks), and what does it know there.  Used by jobs on the bench: exec it, then  R = exam(brains, 'see') ; tell(R, names).
For every copy, over VISITS tables in one uncut life (memory and belly go on), n lives:
  eats     share of all looks at which it got food            brought  what a look brought (1 food, -1/3 hurt)          full  how full, mean
  stays    fed at its last touch: reaches for the same thing      again   what fed it has just failed: reaches for it once more (low is good)      left    two have failed since: reaches for the one that is left (lot .33)      (ga's three, break_table.py: all three in view, no call)
Hands beside it, same rooms:  lot ;  note, one line that never rests (to what looks most like the thing that fed last ; when that fails to another by lot) ;  names, the same kind of line with true names instead of looks (no eye can do better with it: goes on with what fed, leaves what failed, begins anew when all three failed) ;  knows, true names and the rules of the place: six ways the three parts can lie, what a touch brought rules some out, one touch in eight turns all three the same way about (goes for the thing in view that promises most: the ceiling)"""
import sys, os, numpy as np, torch
S0 = 'WORK/'
for p_ in (S0 + 'nursery', S0 + 'nursery/fast9', S0 + 'nursery/gates', S0 + 'nursery/body', S0 + 'maker/day'): p_ in sys.path or sys.path.insert(0, p_)
import plain_5 as J, infant2 as I, table_day as Td
from torch.nn import functional as F
OP, K, A, DEV = 1901858568, I.K, I.A, I.DEV; TRUE = os.environ.get('TRUE', '0') == '1'      # TRUE=1: a hand that met nothing says so (table_day.Table.true) ; left out: 'I rested', as in everything read before 12-30 11:15
BIRTHS = [S0 + f'nursery/out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in (4286, 4283, 4284, 4285)]      # in the order of the lived copies
def stack(files):      # files of one brain each, or lists of brains -> one stack
    q = []
    for f in files: d = torch.load(f, map_location='cpu', weights_only=False) if isinstance(f, str) else f; q += d if isinstance(d, list) else [d]
    b0 = J.load(BIRTHS[:1]); return {k: torch.stack([x[k].float() if k in x else b0[k][0].cpu() for x in q]).to(DEV) for k in b0}
@torch.no_grad()
def exam(p, bank='see', letter='상', n=128, visits=3, seed=5, hand=None, floor=.2, empty=False):
    M = len(p['where']) if hand is None else 1; N = M * n; g = torch.Generator(device=DEV).manual_seed(seed); Rm = type('X', (I.WORLDS[letter],), dict(BANK=Td.bank(bank))); W = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=OP); felt = torch.zeros(N, 17, device=DEV); store = None; ix = torch.arange(N, device=DEV); s_ = torch.zeros(M, 4, device=DEV); C = torch.zeros(M, 3, 2, device=DEV); last = torch.zeros(N, 8, device=DEV); cur = torch.zeros(M, 64, device=DEV)
    for v in range(visits):
        BL = torch.full((N, 6), 1 / 6., device=DEV)
        w = Rm(N, g, True); w.floor, w.harm = floor, 1.
        if v: w.store = store.clone()
        if empty: st, felt = J.fresh(M, n, opts=OP), felt * 0
        fed, bad = torch.full((N,), -1, device=DEV), torch.zeros(N, 3, dtype=torch.bool, device=DEV); val, feds = torch.zeros(N, 3, dtype=torch.bool, device=DEV), torch.full((N,), -1, device=DEV)
        for t in range(64):
            w.sense(); look, near, al = w.look.clone(), w.near.clone(), w.alive.clone(); there = look.abs().sum(2) > 0
            if hand is None: lg, _, _, st = J.beat(p, W(look), W(w.store), W(w.lamp), W(w.sound), W(felt), st, OP); a = lg.reshape(N, A).argmax(1)
            elif hand == 'lot': a = torch.where(there, torch.rand(N, 3, generator=g, device=DEV), -1.).argmax(1)
            elif hand == 'note': wants = torch.where(there, (F.normalize(look, dim=2) * last[:, None]).sum(2), -9.).argmax(1); a = wants
            elif hand == 'knows': ex = BL @ torch.tensor([.3, 0., -.1], device=DEV)[PERM]; sc = torch.where(near >= 0, ex.gather(1, near.clamp(min=0)) + 1e-4 * torch.rand(N, 3, generator=g, device=DEV), -9.); a = torch.where((near >= 0).any(1), sc.argmax(1), K)
            else: nm = torch.arange(3, device=DEV)[None, :, None]; at = near[:, None] == nm; view = at.any(2); sc = torch.where(view, torch.rand(N, 3, generator=g, device=DEV) + 5. * (torch.arange(3, device=DEV)[None] == feds[:, None]) - 9. * val, torch.full((N, 3), -99., device=DEV)); who = sc.argmax(1); a = at[ix, who].float().argmax(1); a = torch.where(view.any(1), a, K)
            all3 = torch.stack([(near == k).any(1) for k in range(3)], 1).all(1); x = torch.where(a < K, near[ix, a.clamp(max=2)], -1); nbad = bad.sum(1); bf = bad[ix, fed.clamp(min=0)] & (fed >= 0); ok = all3 & (fed >= 0) & (a < K)
            for j, (m, y) in enumerate(((ok & (nbad == 0), x == fed), (ok & (nbad == 1) & bf, x == fed), (ok & (nbad == 2), (x >= 0) & ~bad[ix, x.clamp(min=0)]))): C[:, j, 0] += W(m).sum(1); C[:, j, 1] += W(m & y).sum(1)
            r, e, *_ = w.step(a); h, sv = w.met, w.savour.float(); cur[:, t] += W(sv > 0).sum(1); s_ += torch.stack([W(sv > 0).sum(1), W(sv / .3).sum(1), W(w.store).sum(1), W(a == K).sum(1)], 1)
            if hand == 'note': sm = F.normalize(look, dim=2); ate = (sv > 0) & (e < K); miss = ~ate & (a < K); oth = (wants + 1 + torch.randint(0, 2, (N,), generator=g, device=DEV)) % 3; last = torch.where(ate[:, None], sm[ix, e.clamp(max=2)], torch.where(miss[:, None], sm[ix, oth], last))
            t_ = h >= 0; f_ = t_ & (sv > 0); hk = F.one_hot(h.clamp(min=0), 3).bool()
            if hand == 'knows': pt = torch.where(sv > .01, 0, torch.where(sv < -.01, 2, 1)); fit = (PERM.T[h.clamp(min=0)] == pt[:, None]).float(); q_ = BL * fit; q_ = torch.where(q_.sum(1, keepdim=True) > 0, q_ / q_.sum(1, keepdim=True).clamp(min=1e-9), 1 / 6.); q2 = 7 / 8 * q_; [q2.scatter_add_(1, NEXT[c][None].expand(N, 6), q_ / 16) for c in (0, 1)]; BL = torch.where(t_[:, None], q2, BL)
            if hand == 'names': feds = torch.where(f_, h, torch.where(t_ & (h == feds), -1, feds)); val = torch.where(f_[:, None], torch.zeros_like(val), val | (hk & t_[:, None])); val = torch.where(val.all(1, keepdim=True), hk, val)
            full_ = bad.all(1) | ((bad | hk).all(1) & ~bad[ix, h.clamp(min=0)]); bad = torch.where(f_[:, None], torch.zeros_like(bad), torch.where((t_ & full_)[:, None], hk, bad | (hk & t_[:, None]))); fed = torch.where(f_, h, fed); felt = J.felt_of(look, e, a, sv, al.float()); felt = w.true(felt, look, e, a) if TRUE else felt
        store = w.store.clone()
    exam.curve = (cur / (n * visits)).cpu(); q = s_ / (n * 64 * visits); c = C[..., 1] / C[..., 0].clamp(min=1); return torch.cat([q[:, :3], c, q[:, 3:]], 1).cpu(), C[..., 0].cpu()
PERM = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]], device=DEV); NEXT = torch.tensor([[next(j for j in range(6) if (PERM[j] == (PERM[i] + c) % 3).all()) for i in range(6)] for c in (1, 2)], device=DEV)      # PERM: which part each thing has ; NEXT: where the six go when all turn by one, by two
CUTS = ((0, 4), (4, 8), (8, 16), (16, 32), (32, 64))      # Harlow 1949: the learning is seen in how soon a new problem is mastered: eats at looks 1-4, 5-8, 9-16, 17-32, 33-64 of a new table
curve = lambda c: ' '.join(f'{float(c[..., a:b].mean()):.2f}' for a, b in CUTS)
HEAD = 'eats  brought full | stays again left | rests'
def line(name, r): print(f'{name:44s} ' + ' '.join(f'{float(x):.3f}' for x in r[:3]) + ' | ' + ' '.join(f'{float(x):.2f}' for x in r[3:6]) + f' | {float(r[6]):.2f}', flush=True)
def beside(bank, n=1024, **kw): print(f'--- tables: {bank} {kw.get("letter", "")}   {HEAD}'); [line('   hand: ' + h, exam(None, bank, n=n, hand=h, **kw)[0][0]) for h in ('lot', 'note', 'names', 'knows')]
