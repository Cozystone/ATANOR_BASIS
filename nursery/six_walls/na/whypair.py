# seat na: where does the board of pairs lose inside a real brain?  For each kind of pair, last half of a visit: right by the hand | right if the best-believed voice alone chose | right if the patch that ought to know chose alone | belief in that patch, in the old self | which voices are believed      python whypair.py N ROOMS BRAIN..
import sys, os, math; ARG = sys.argv[1:]; sys.path[:0] = ['fast9', '.', 'gates', 'body', '../na_check']; sys.argv = ['x', '-']
import gift; import torch, plain_5 as J, anyroom as Y, roomLot as RL, infant2 as I; torch.set_num_threads(int(os.environ.get('TH', 6))); N, ROOMS, FILES = int(ARG[0]), ARG[1].split(','), ARG[2:]; M = len(FILES); p = J.load(FILES); ON = gift.OP; f = lambda x: ' '.join('%.2f' % float(v) for v in x); KNOW = dict(SC='LL', SP='LP', CP='LP', SL='LA', CL='LA', SN='LS', CN='LS', PL='PA', PN='PS', S='L', C='L', P='P', SB='LE', CB='LE', PB='PE'); seen = []; _b = J.beat; G1, GB, GV, A = J.G1, J.GB, J.GV, 4
def beat(*a, **k): o = _b(*a, **k); s5 = o[3][5]; seen.append((o[0].float(), s5[..., GB + G1:J.O1].reshape(M, -1, G1, A).float(), s5[..., J.O1:J.O1 + GV].float(), s5[..., GB:GB + G1].float())); return o
J.beat = beat
for rm in ROOMS:
    c = ['SCPLNB'.index(x) for x in rm]; keep = []; base = type('q', (RL.Lot,), dict(only=(c[0], c[1] if len(c) > 1 else RL.O)))
    class Q(base):
        def start(s): super().start(); s.b = []; keep.append(s)
        def step(s, a): s.b.append(s.best.clone()); return super().step(a)
    I.WORLDS['~'] = Q; seen.clear()
    with torch.no_grad(): Y.lives(p, [('~', N)], ON, 731407, True, floors=(.2,))
    best = torch.stack(keep[0].b).view(64, M, N)[32:]; hand = torch.stack([x[0] for x in seen])[32:].argmax(-1); pd = torch.stack([x[1] for x in seen])[32:]; tr = torch.stack([x[2] for x in seen])[32:]; ok = lambda ch: (ch == best).float().mean((0, 2)); v = GB + J.PAT.index(KNOW[rm]) if KNOW[rm] in J.PAT else 0; most = tr.argmax(-1); alone = pd.gather(3, most[..., None, None].expand(*most.shape, 1, A))[..., 0, :].argmax(-1); mix = (pd[..., :GV, :] * tr[..., None]).sum(3).argmax(-1); three = pd[..., :3].argmax(-1); nm = [str(i) for i in range(GB)] + J.PAT
    old = tr[..., :16].sum(-1).mean((0, 2)); top = tr.mean((0, 2)); print(rm, '| hand', f(ok(hand)), '| best-believed voice alone', f(ok(alone)), f'| {KNOW[rm]} alone', f(ok(pd[..., v, :].argmax(-1))), f'| {KNOW[rm]} among the three things', f(ok(three[..., v])), '| voices mixed by belief', f(ok(mix)), f'| belief in {KNOW[rm]}', f(tr[..., v].mean((0, 2))), '| in the old sheets', f(old), '| rests', f((hand == 3).float().mean((0, 2))), '| most believed', ' / '.join(' '.join(f'{nm[k]} {float(top[m, k]):.2f}' for k in top[m].argsort(descending=True)[:4].tolist()) for m in range(M)), flush=True)
