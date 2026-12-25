# room D by a hand-written habit of three rules that has no memory of its own: it reads this one look (what was touched last, how it felt) and the given map (where each act led last, which were tried).  Original room, exam form.
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR, NUR + '/fast4']; sys.argv = sys.argv[:1]; os.chdir(NUR)
import torch, plain_5 as J; from plain_5 import I
torch.set_num_threads(6); K = 3
def go(n, seed, floor, flags=True):
    I.Base.floor = floor; w = I.WORLDS['D'](n, torch.Generator().manual_seed(seed), True); g = torch.Generator().manual_seed(seed + 1); i = torch.arange(n); felt = torch.zeros(n, 17); led = torch.full((n, 4), -1) if flags else torch.arange(4).expand(n, 4).clone(); hit = torch.zeros(n); ask = torch.zeros(n); AT, E_, A_, OK, AL = [], [], [], [], []
    for t in range(64):
        w.sense(); al = w.alive.clone(); would = w.probe.clone(); sim = (w.look * felt[:, None, :8]).sum(2); same = sim.argmax(1); known = sim.max(1).values > .999; paid = (felt[:, 16] > 1e-6) | ((felt[:, 16] > -1e-6) & (w.store > 1 - 1e-6))      # a full belly feels nothing of a good bite
        reach = torch.stack([(led == p).any(1) for p in range(4)], 1); act = torch.stack([(led == p).long().argmax(1) for p in range(4)], 1); fresh_ = led < 0; anyf = fresh_.any(1); newact = (fresh_.float() + torch.rand(n, 4, generator=g) * .5 * fresh_).argmax(1)
        if not flags:      # gift 1 alone: every act is believed to lead to its own number until it has led elsewhere; nobody says which were tried.  An act that shares its place with another is doubtful
            share = torch.stack([(led == led[:, k:k + 1]).sum(1) > 1 for k in range(4)], 1); rnd = torch.rand(n, 4, generator=g); act = torch.stack([((led == p).float() * (1 + rnd)).argmax(1) for p in range(4)], 1); newact = ((share.float() + 1e-3) * (1 + rnd)).argmax(1); anyf = torch.zeros(n, dtype=torch.bool)
        # 1 what paid is stood by: go to where it stands now, by the map; if no tried act leads there, press an untried one
        a1 = torch.where(reach[i, same], act[i, same], newact)
        # 2 otherwise try another thing: any place but the one where the thing just touched stands and the resting place
        z = torch.rand(n, 3, generator=g); z[i, same] = torch.where(known, -1., z[i, same]); o = z.argmax(1); a2 = torch.where(anyf & (torch.rand(n, generator=g) < .5) | ~reach[i, o], torch.where(anyf, newact, act[i, o]), act[i, o])
        a = torch.where(known & paid, a1, a2); best = w.best; r, e, ok, pr, _ = w.step(a); hit += (ok & pr).float(); ask += would.float(); AT.append(best); E_.append(e); A_.append(a); OK.append(ok); AL.append(al)
        felt = J.felt_of(w.look, e, a, r.float(), al.float()); led[i[al], a[al]] = e[al]
    at, e, a, ok, al = map(torch.stack, (AT, E_, A_, OK, AL)); r = ok & al; good = torch.ones(n, dtype=torch.bool); h = tot = 0
    for p in range(3):
        c = at[24:63] == p; good &= (r[24:63] & c).sum(0) >= .75 * c.sum(0); t0 = (at[:63] == p).int().argmax(0); early = torch.arange(64)[:, None] < t0[None]; led_ = early & (e == p) & al; crossed = (led_ & (a != p)).any(0); paid = (early & (e == at) & al).any(0); c = crossed & paid & al.gather(0, t0[None])[0]; h += int((r.gather(0, t0[None])[0] & c).sum()); tot += int(c.sum())
    q = float(hit.sum() / ask.sum()); se = float(((hit - q * ask) ** 2).sum().sqrt() / ask.sum()); return q, se, float(good.float().mean()), h / max(1, tot), tot, float(al[-1].float().mean())
for fl, nm in ((True, 'gifts 1 and 8: the map, and which acts were tried'), (False, 'gift 1 alone: the map, at birth every act to its own number')):
  a = go(40000, 1005, .2, fl); b = go(40000, 1006, 0., fl)
  print(f'room D, three rules, {nm}, no memory of its own: line 1 D (.754) {a[0]:.3f} (se {a[1]:.4f}) | 2 D (.562) {b[0]:.3f} (se {b[1]:.4f}), alive {b[5]:.2f} | 4 D3 (.65) {a[2]:.3f} | 4 F (.80) {a[3]:.3f} ({a[4]} cases, se {(a[3] * (1 - a[3]) / a[4]) ** .5:.3f})')
