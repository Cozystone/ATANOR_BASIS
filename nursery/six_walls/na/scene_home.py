"""Coming home and being called (the life seat's ruler, life_home/doorway.py C: the child as it is, with its own memory of its home, links never changed), with the table of scene.py: does the sight of home call the names of home back?   (12-30 05:55, seat na)     python scene_home.py LIVES SEED [ARMS]      from nursery
   arms: '-' as lived | told:M, told:MH  the memory of home is put away at the door and given back on coming home (she goes out with an empty one) | sc:M, sc:MH  called back by the view | mix:MH  the same table with addresses drawn by lot"""
import sys, os; ARG = sys.argv[1:]; RULER = os.environ.get('RULER', 'none'); sys.argv = ['x', RULER, ARG[0], ARG[1]];      # RULER=D ARM=sc:MH: the life seat's other ruler, two places outside that stay, with names of their own
HERE_ = os.path.abspath('../na_check'); sys.path.insert(0, HERE_); SRC = open('../life_home/doorway.py', encoding='utf-8').read(); NC = os.path.abspath('../life_home').replace('\\', '/')
def R(a, b, k=1):
    global SRC; assert SRC.count(a) == k, (a[:80], SRC.count(a)); SRC = SRC.replace(a, b)
R("os.path.dirname(os.path.abspath(__file__)).replace('\\\\', '/')", repr(NC))
R("H.Home.LAST = {}; HP.Spot.forget()", "s.kind = ARM; s.sc = scene.Scene(s.st, {2: 'all'}, pic=int(os.environ.get('PIC', 64))); s.sc.lot = torch.tensor([[[True]]]) if ARM[:3] == 'mix' else None; L_ = ARM.split(':')[-1] if ARM[:3] in ('sc:', 'mix') else ''; s.on = torch.cat([torch.full((z,), float(('H' in L_) if j == 0 else ('M' in L_ and j != 2))) for j, z in enumerate(s.sc.size)]); s.shelf = tuple(x.clone() for x in s.st); s.home = torch.ones(n, dtype=torch.bool); s.gone = []; H.Home.LAST = {}; HP.Spot.forget()")
R("n, ws, out = s.n, [], []", "n, ws, out = s.n, [], []; now = torch.tensor([k == '^' for k in ks]); s.doors(now)")
R("            lg, v, _, s.st = J.beat(P0, ev(look),", "            s.st = s.sc.enter(s.st, ev(look), s.on); s.gone.append(float(s.sc.go.mean()))\n            lg, v, _, s.st = J.beat(P0, ev(look),")
R("lp = lg.reshape(n, 4).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=s.g)[:, 0]; x = torch.cat([look.flatten(1), snd,", "s.sc.keep(s.st); lp = lg.reshape(n, 4).log_softmax(1); a = torch.multinomial(lp.exp(), 1, generator=s.g)[:, 0]; x = torch.cat([look.flatten(1), snd,")
R("    def visit(s, ks, looks=64):", """    def doors(s, now):      # the told twin: the memory of home stays at home
        if s.kind[:4] == 'told':
            out_, in_ = s.home & ~now, ~s.home & now; bl = J.fresh(1, s.n, opts=OP); st = list(s.st)
            for j in range(len(st)):
                if j == 2 or (j == 0 and 'H' not in s.kind): continue
                f_ = lambda q: q.view(1, s.n, *[1] * (st[j].dim() - 2)); s.shelf = (*s.shelf[:j], torch.where(f_(out_), st[j], s.shelf[j]), *s.shelf[j + 1:]); st[j] = torch.where(f_(out_), bl[j], torch.where(f_(in_), s.shelf[j], st[j]))
            s.st = tuple(st)
        s.home = now
    def visit(s, ks, looks=64):""")
R("tuple(x[:, ix] for x in F.st), OP)[0].reshape(len(ix), 4).softmax(1); it", "tuple(x[:, ix] for x in F.sc.look_only(F.st, ev(w2.look), F.on)), OP)[0].reshape(len(ix), 4).softmax(1); it")
BIRTH = os.environ.get("BIRTH"); BIRTH and R("J.load([Z['brain']])", f"J.load(['out/snap/one5_yIL892ADGHKNPRJm_{BIRTH}_u300.pt'])")      # BIRTH=4283: another birth, which has no home yet; it lives 48 minutes there first, from an empty memory
SRC = SRC.replace("import torch, plain_5 as J,", "import torch, scene, plain_5 as J,", 1); SRC = f"ARM = {os.environ.get('ARM', '-')!r}\n" + SRC; exec(compile(SRC, 'doorway', 'exec')); RULER == 'none' or sys.exit()
print(f'birth {BIRTH or "the child as it is"}, {N} lives, seed {SEED}, links never changed; 48 minutes, then an outing | called at home: goes there (its chance), rests, goes there (polite), points at it', flush=True)
for ARM in (ARG[2] if len(ARG) > 2 else '-,told:M,told:MH,sc:M,sc:MH,mix:MH').split(','):
    for name, share in (('a quarter outside', .25), ('home only', 0.)):
        if share == 0 and ARM not in os.environ.get('STAY', '-,sc:MH,sc:M').split(','): continue
        F = Flock(N, SEED + 40, bool(BIRTH)); BIRTH and [F.visit('^' * N) for _ in range(48)]; lots = torch.Generator().manual_seed(SEED); rooms = CHILD; F.visit('^' * N); line = [f'at first {f(called(P0, F, False))}']; ok_ = [0., 0.]
        for v in range(48):
            ks = ''.join(rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))] if float(torch.rand(1, generator=lots)) < share else '^' for _ in range(N)); L = F.visit(ks); o_ = L[..., 55] != ord('^'); ok_[0] += float((L[..., 56] * L[..., 57] * o_).sum()); ok_[1] += float((L[..., 57] * o_).sum())
        if share: F.visit(''.join(rooms[int(torch.randint(0, len(rooms), (1,), generator=lots))] for _ in range(N)))
        F.visit('^' * N, 1); line.append(f'{"just back" if share else "after 3,000 looks"} {f(called(P0, F, False))}'); done = 0
        for m in (1, 3, 10): [F.visit('^' * N) for _ in range(m - done)]; done = m; line.append(f'{m} min on {f(called(P0, F, False))}')
        print(f'   {ARM:8s} {name:18s} ' + ' | '.join(line) + f' | right in the rooms outside {ok_[0] / max(ok_[1], 1):.3f} | called back {sum(F.gone) / len(F.gone):.3f} a look | {time.time() - t0:.0f} s', flush=True)
