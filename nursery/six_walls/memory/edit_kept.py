def edit(p, pairs):
    t = open(p, encoding='utf-8', newline='').read()
    for a, b in pairs:
        assert t.count(a) == 1, (p, t.count(a), a[:90]); t = t.replace(a, b)
    open(p, 'w', encoding='utf-8', newline='').write(t)
edit('kept.py', [("NM, len(next(iter(P.values()))));", "NM, len(next(iter(P.values()))), free=os.environ.get('FREE') == '1');"), ("s.T.outer(d, s.T.DL, s.T.DR); s.T.nd += 1", "s.T.take(d)"),
 ("Family: online EWC", "FREE=1: links that childhood never pushed may move (12-30 05:45; without it they stand still, as in Walk).  Since 05:45 hold() also counts the links that are not part of a matrix.\nFamily: online EWC")])
t = open('kept_check2.py', encoding='utf-8').read()
def put(a, b):
    global t; assert t.count(a) == 1, (t.count(a), a[:80]); t = t.replace(a, b)
put("        lg, t = ask(P, v, M, 32, g); opt.zero_grad(); loss =", "        lg, t = ask(P, v, M, 32, g) if not (AGAIN and n) else mixed(P, n, g); opt.zero_grad(); loss =")
put("for n in range(NIGHTS):\n    t0 = time.time();", """AGAIN = int(os.environ.get('AGAIN', 0))      # of the 32 dreams of a step so many are names of earlier nights, said again, with what they mean; for the copies `held`
def mixed(P, n, g): o = torch.rand(M, 32, 3, generator=g).argsort(2); k = 3 * n + torch.randint(0, 3, (M, 32), generator=g); old = torch.randint(0, 3 * n, (M, 32), generator=g); k = torch.where((torch.arange(32)[None] < AGAIN) & held[:, None], old, k); return J.beat(P, COL[o], torch.rand(M, 32, generator=g) * .8 + .2, torch.ones(M, 32), w[torch.arange(M)[:, None], k], torch.zeros(M, 32, 17), J.fresh(M, 32, opts=OP), OP)[0], (o == (k % 3)[..., None]).float().argmax(2)
for n in range(NIGHTS):
    t0 = time.time();""")
put("(None if STAY else opt.hold(", "(None if STAY or AGAIN else opt.hold(")
open('kept_check2.py', 'w', encoding='utf-8', newline='\n').write(t)
