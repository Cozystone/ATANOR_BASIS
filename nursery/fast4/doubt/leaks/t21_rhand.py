# room R by a habit with no memory of its own that reads the one look and what the second sheet's stamp still holds of the look before (gift 256): the lamp as it was.  Eight numbers (how often to do what when nothing was paid, and how high the belly must be to believe in bad luck), found by climbing in the LIVED form, every look counting; then tried in the exam form.  store=False: the same rules without the old lamp.
import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR, NUR + '/fast4']; ARG, sys.argv = sys.argv[1:], sys.argv[:1]; os.chdir(NUR)
import torch, plain_5 as J; from plain_5 import I
torch.set_num_threads(6)
def go(q, n, seed, exam, store=True, alone=False, every=False):
    I.Base.floor = 0. if alone else .2; w = I.WORLDS['R'](n, torch.Generator().manual_seed(seed), exam); g = torch.Generator().manual_seed(seed + 1); i = torch.arange(n); felt = torch.zeros(n, 17); was = torch.zeros(n); hit = torch.zeros(n); ask = torch.zeros(n); cell = torch.zeros(4, 2); lampwas = None
    for t in range(64):
        w.sense(); al = w.alive.clone(); would = w.probe.clone(); lamp = w.lamp.clone(); sim = (w.look * felt[:, None, :8]).sum(2); same = sim.argmax(1); thing = sim.max(1).values > .999; rested = felt[:, 11] > .5; f = felt[:, 16]; paid = (f > 1e-6) | ((f > -1e-6) & (w.store > 1 - 1e-6)); u = torch.rand(n, 4, generator=g); ch = (lamp != was) if store else torch.zeros(n, dtype=torch.bool)
        z = torch.rand(n, 3, generator=g); anything = z.argmax(1); z = z.clone(); z[i, same] = torch.where(thing, -1., z[i, same]); other = z.argmax(1); rest = torch.full((n,), 3); high = w.store > q[7]
        a = torch.where(paid & thing, torch.where(ch, rest, same), torch.where(paid & rested, torch.where(ch, anything, rest), rest))
        t_same = torch.where(high & (u[:, 0] < q[5]), same, torch.where(u[:, 1] < q[0], rest, other)); t_ch = torch.where(u[:, 1] < q[1], rest, torch.where(u[:, 2] < q[6], same, other)); r_same = torch.where(high & (u[:, 0] < q[4]), rest, torch.where(u[:, 1] < q[2], rest, anything)); r_ch = torch.where(u[:, 1] < q[3], rest, anything)
        a = torch.where(~paid & thing, torch.where(ch, t_ch, t_same), a); a = torch.where(~paid & rested, torch.where(ch, r_ch, r_same), a); a = torch.where(~thing & ~rested, anything, a)
        best = w.best; r, e, ok, pr, _ = w.step(a); cnt = al if every else would if alone else pr; hit += (ok & cnt & al).float(); ask += cnt.float()
        if lampwas is not None:
            sw = pr & (lamp != lampwas)
            for c in range(4): k = sw & ((lamp > .5) == bool(c & 1)) & ((best == 3) == bool(c & 2)); cell[c, 0] += (ok & k).sum(); cell[c, 1] += k.sum()
        lampwas = lamp; was = lamp * al; felt = J.felt_of(w.look, e, a, r.float(), al.float())
    m = float(hit.sum() / ask.sum()); return m, float(((hit - m * ask) ** 2).sum().sqrt() / ask.sum()), (cell[:, 0] / cell[:, 1].clamp(min=1)).tolist()
def climb(store, exam, every, steps, seed=0, alone=False):
    g = torch.Generator().manual_seed(seed); q = torch.tensor([.3, .6, .3, .6, .5, .5, .2, .5]); best = go(q, 12000, 1, exam, store, alone, every)[0]; s = .25
    for k in range(steps):
        c = (q + s * torch.randn(8, generator=g) * (torch.rand(8, generator=g) < .5)).clamp(0, 1); v = go(c, 12000, 1 + k // 40, exam, store, alone, every)[0]
        if k % 40 == 0: best = go(q, 12000, 1 + k // 40, exam, store, alone, every)[0]
        if v > best: q, best = c, v
        s = max(.04, s * .992)
    return q
t0 = time.time(); steps = int(ARG[0]) if ARG else 300
for store in (True, False):
    for exam, every, nm in ((False, True, 'found in the lived form, every look counting'), (True, False, 'found in the exam form')):
        q = climb(store, exam, every, steps); a, b = go(q, 60000, 9001, True, store), go(q, 60000, 9002, True, store, True); print(f"room R, {'with the lamp of the look before' if store else 'the one look only':32s} | {nm:46s} | line 1 R (.841) {a[0]:.3f} (se {a[1]:.4f}) | 2 R (.881) {b[0]:.3f} (se {b[1]:.4f}) | the four lamp cases (4 R4, .65) " + ' '.join(f'{x:.2f}' for x in a[2]) + f' | numbers ' + ' '.join(f'{x:.2f}' for x in q.tolist()) + f' | {time.time() - t0:.0f} s', flush=True)
