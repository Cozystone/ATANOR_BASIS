"""critic: the scores the fast rooms wrote into trial/v1.log and trial/v2.log at 300 updates (256 lives a number, belly running on through the doors) against the slow twin's rooms with the slow judge's net (n lives).  Same infants, other dice.   python fast_against_twin.py N"""
import sys, re; from infants import *; from lands import LIVED
@torch.no_grad()
def sheet(p, opts, n, seed, how):
    g = torch.Generator(device=DEV).manual_seed(seed); w = WV(n, g, True, only=list(LIVED) if how == 'lived' else None, lawless=how == 'lawless'); st = J.fresh(1, n, opts=opts); felt = torch.zeros(n, 17); i = torch.arange(n); wrong = []; V = lambda x: x.view(1, n, *x.shape[1:]).float()
    for t in range(128):
        w.sense()
        if how in ('hands', 'doors'):
            new = J.fresh(1, n, opts=opts); d = w.door.view(1, n); new = new[:3] + ((st[3],) if how == 'hands' else (new[3],)); st = tuple(torch.where(d.view(1, n, *[1] * (x.dim() - 2)), x, y) for x, y in zip(new, st)); felt = torch.where(w.door[:, None], 0., felt)
        look, al = w.look, w.alive.float(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts, el=None); a = lg.reshape(n, A).argmax(1); r, e, ok, pr, _ = w.step(a); felt = J.felt_of(look, e, a, r, al); led = st[3].view(n, A, A); on = al > 0; led[i[on], a[on]] = torch.eye(A)[e[on]]; wrong.append(~ok)
    x = torch.stack(wrong, 1).view(n, 16, 8).float().sum(2); y = torch.stack([x[:, 0], x[:, 1:4].mean(1), x[:, 8:].mean(1)], 1); return y.mean(0), y.std(0)
n = int(sys.argv[1]); Z = {}
for run in ('v1', 'v2'):
    for line in open(NURSERY / f'trial/{run}.log', encoding='utf-8', errors='replace'):
        m = re.match(r'\S+ (v\w+_V_\d+) 300 .*9-16 (\|.*)', line)
        if not m: continue
        tag = m.group(1); gifts = 85724425 if tag.startswith('v2') else 18615561 if int(tag[-4:]) < 4291 else 18615560; p = J.load([f'out/snap/{tag}_u300.pt']); out = []
        for part in m.group(2).split('|')[1:]:
            k, v = part.split(); 
            if k == 'wiped': continue
            f = torch.tensor([float(x) for x in v.split('/')]); mu, sd = sheet(p, gifts, n, 77, k); z = (f - mu) / (sd * (1 / 256 + 1 / n) ** .5); Z.setdefault(k, []).append(z); out.append(f'{k} ' + ' '.join('%.2f/%.2f' % (float(a), float(b)) for a, b in zip(f, mu)))
        print(tag, '| fast/twin, room 1, 2-4, 9-16 |', ' | '.join(out), flush=True)
for k, v in Z.items(): z = torch.stack(v); print(f'{k:8s} z mean {" ".join("%+.2f" % float(x) for x in z.mean(0))}, squares summed {float((z * z).sum()):.0f} on {z.numel()}, largest {float(z.abs().max()):.1f}')
