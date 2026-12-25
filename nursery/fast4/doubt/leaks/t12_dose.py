# "a short look gives a short strong taste, a long one a long weak one, the dose is the same": how far does one bite move the core, by the length of its look?  Same life, same scene, only the length of the bite's look (and so its strength) differs.  Processor, plain_5 in double precision, 16 practice infants.
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
NUR = 'D:/claude-tmp/claude/s/395610002517/scratchpad/nursery'; sys.path[:0] = [NUR, NUR + '/fast4']; sys.argv = sys.argv[:1]; os.chdir(NUR)
import torch, plain_5 as PL; torch.set_num_threads(6); dbl = torch.double; whole = lambda s: 1 - (1 - s) ** 2
G = {**{b: 18352385 for b in range(4271, 4275)}, **{b: 18353409 for b in range(4275, 4279)}, **{b: 18353417 for b in range(4279, 4283)}, **{b: 18615561 for b in range(4283, 4287)}}
g = torch.Generator().manual_seed(3); n = 200; out = {}
for b, op in G.items():
    sd = torch.load(f'out/snap/tp_ADGHKNPR_{b}_u600.pt', weights_only=True); p = {k: v[None].double() for k, v in sd.items()}
    for k, z in (('after.weight', (24, 24)), ('gain.weight', (128, 176)), ('rest.key', (24,)), ('rest.where', (128,))): p.setdefault(k, torch.zeros(1, *z, dtype=dbl))
    B = torch.randn(n, 3, 8, generator=g, dtype=dbl); B = B / B.norm(dim=2, keepdim=True); i = torch.arange(n); E = lambda x: x[None]; zero = torch.zeros(n, dtype=dbl); m = torch.tensor([5, 8, 11])[torch.randint(0, 3, (n,), generator=g)]
    st = PL.fresh(1, n, dbl, op); store = torch.full((n,), .5, dtype=dbl); felt = torch.zeros(n, 17, dtype=dbl); clock = m.clone().double(); one = torch.ones(1, n, dtype=dbl); al = torch.ones(n, 1, dtype=dbl) if False else torch.ones(n, dtype=dbl)
    # a led hand at one look a second: rest until the food is ripe, then take it; thirty seconds, then the bite of interest
    for t in range(40):
        o = torch.rand(n, 3, generator=g).argsort(1); look = B[i[:, None], o]; food = (o == 0).long().argmax(1); _, _, _, st = PL.beat(p, E(look), E(store), E(zero), E(torch.zeros(n, 8, dtype=dbl)), E(felt), st, op, one); ripe = clock >= m; e = torch.where(ripe, food, 3); last = (t >= 25) & ripe
        dv = torch.where(ripe, .4 * (1 - .2 * (clock - m)).clamp(min=0), 0.).double(); new = (store + dv - .02).clamp(.2, 1.); r = whole(new) - whole(store); fe = PL.felt_of(look, e, e, r, al)
        if t >= 25: 
            if t == 25: done = torch.zeros(n, dtype=torch.bool); keep = {}
            take = last & ~done
            if bool(take.any()):
                for L in (.25, .5, 1., 2.):
                    nw = (store + dv - .02 * L).clamp(.2, 1.); f2 = PL.felt_of(look, e, e, (whole(nw) - whole(store)) / L, al); o2 = o; h0 = st[0]
                    _, _, _, s2 = PL.beat(p, E(look), E(nw), E(zero), E(torch.zeros(n, 8, dtype=dbl)), E(f2), st, op, one * L); f3 = PL.felt_of(look, e, e, (whole(nw) - whole(store)), al); _, _, _, s3 = PL.beat(p, E(look), E(nw), E(zero), E(torch.zeros(n, 8, dtype=dbl)), E(f3), st, op, one * L)
                    for nm, s in (('by the second', s2), ('whole', s3)): keep.setdefault((nm, L), []).append(((s[0] - h0)[0][take]))
            done |= take
        store = new; felt = fe; clock = torch.where(ripe, 0., clock + 1)
    for nm in ('by the second', 'whole'):
        ref = torch.cat(keep[nm, 1.]); 
        for L in (.25, .5, 2.): v = torch.cat(keep[nm, L]); out.setdefault((nm, L), []).append((float((v.norm(dim=1) / ref.norm(dim=1)).mean()), float((torch.cosine_similarity(v, ref, dim=1)).mean()), float(((v * ref).sum(1) / (ref * ref).sum(1)).mean())))
print('how far one bite moves the core, against the same bite in a look of one second (16 infants, se over infants): size of the move, its direction (cosine), its part along the move of a whole second')
for (nm, L), v in out.items(): v = torch.tensor(v); print(f'  {nm:14s} look of {L:4} s: size {float(v[:, 0].mean()):.2f} ({float(v[:, 0].std() / 4):.2f}), cosine {float(v[:, 1].mean()):.2f} ({float(v[:, 1].std() / 4):.2f}), part {float(v[:, 2].mean()):.2f} ({float(v[:, 2].std() / 4):.2f})')
