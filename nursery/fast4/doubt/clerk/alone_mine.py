"""line 2 and the wiped twins written once more from the words of the lines: nobody holds the belly; every beat the infant would have been asked had it lived counts, the dead are wrong; room N: the questions of an eater who is on time.  Original rooms, slow net, processor.  Beside it what rooms.txt and alone.txt say.
   python alone_mine.py LIVES SEED FILE:GIFTS .."""
import os, sys, json, re
ARG2 = sys.argv[1:]; sys.argv = sys.argv[:1] + ['1', '1', 'x']; MINE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, MINE)
import torch, mine as Mi
from mine import J, I, A, L, NUR
@torch.no_grad()
def sit(p, room, n, seed, opts, floor, wipe=False, say='true'):
    M = len(p['where']); N = M * n; g = torch.Generator().manual_seed(seed); I.Base.floor = floor; I.WH.say = say; w = I.WORLDS[room](N, g, True); V = lambda x: x.view(M, n, *x.shape[1:]).float(); st = J.fresh(M, n, opts=opts); felt = torch.zeros(N, 17); i = torch.arange(N); eye = torch.eye(A); hit, seen, all_ = [torch.zeros(N) for _ in range(3)]
    for _ in range(L):
        w.sense(); st = J.fresh(M, n, opts=opts) if wipe else st; look, al, was, would = w.look, w.alive.float(), w.alive.clone(), w.probe.clone(); lg, _, _, st = J.beat(p, V(look), V(w.store), V(w.lamp), V(w.sound), V(felt), st, opts); a = lg.reshape(N, A).argmax(1); r, e, ok, pr, _ = w.step(a); hit += (ok & would & was).float(); seen += (would & was).float(); all_ += would.float(); felt = J.felt_of(look, e, a, r, al); led = st[3].view(N, A, A); led[i[was], a[was]] = eye[e[was]]
    if room == 'N': all_ = torch.tensor([sum(1 for t in range(24, 64) if t % (int(q) + 1) in (0, int(q))) for q in w.tau]).float()
    I.Base.floor = 0.; I.WH.say = 'true'; return [x.view(M, n).double() for x in (hit, seen, all_)]
def share(h, k): q = h.sum(1) / k.sum(1); return q, ((h - q[:, None] * k) ** 2).sum(1).sqrt() / k.sum(1)
n, seed = int(ARG2[0]), int(ARG2[1]); T = NUR + '/trial/hard4_tp_u600_7/'; al = {}; pl = {}
for x in open(T + 'alone.txt', encoding='utf-8'):
    if x.startswith('JSON {'): r = json.loads(x[5:]); al[r['file']] = {**r['rooms'], 'N': r['rooms'].get('Nall') or r.get('Nall')}
for x in open(T + 'rooms.txt', encoding='utf-8'):
    m = re.match(r'(\S+_u\d+) \|', x)
    if m:
        for k, v, w in re.findall(r'\| ([A-Z]) ([\d.]+)/([\d.]+)', x): pl.setdefault(m[1], {})[k] = (float(v), float(w))
se = json.load(open(MINE + '/se_tp.json')); Z = []
print('infant room | held: mine, rooms.txt | its twin (wiped; H: larger of silent and swapped): mine, rooms.txt | alone: mine (error), alone.txt (error) z | alone, twin: mine, alone.txt')
for f, o in [x.rsplit(':', 1) for x in ARG2[2:]]:
    p = J.load([f]); nm = os.path.basename(f)[:-3]
    for c, k in enumerate('ADGHKNPR'):
        m = n * (4 if k == 'G' else 1); s = seed * 100 + c; fl = 0. if k == 'H' else .2; h, q, a = sit(p, k, m, s, int(o), fl); held = share(h, q)[0]
        if k == 'H': tw = max(float(share(*sit(p, k, m, s, int(o), 0., say=y)[:2])[0]) for y in ('silent', 'swapped'))
        else: tw = float(share(*sit(p, k, m, s, int(o), .2, wipe=True)[:2])[0])
        h, q, a = sit(p, k, m, s + 50, int(o), 0.); v, e = share(h, a); h, q, a = sit(p, k, m, s + 50, int(o), 0., wipe=True); wv = float(share(h, a)[0]) if k != 'H' else tw; z = (float(v) - al[nm][k]['right']) / (float(e) ** 2 + al[nm][k]['se'] ** 2) ** .5; Z.append(z)
        print(f"{nm[-10:]} {k} | {float(held):.3f} {pl[nm][k][0]:.3f} | {tw:.3f} {pl[nm][k][1]:.2f} | {float(v):.3f} ({float(e):.4f}) {al[nm][k]['right']:.3f} ({al[nm][k]['se']:.4f}) {z:+.1f} | {wv:.3f} {al[nm][k]['wiped']:.3f}", flush=True)
print('alone against alone.txt:', len(Z), 'comparisons, rms z %.2f, largest %.2f' % ((sum(z * z for z in Z) / len(Z)) ** .5, max(map(abs, Z))))
