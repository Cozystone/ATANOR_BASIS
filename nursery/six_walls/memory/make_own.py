"""makes memory_seat/flock_own.py out of the lead's present night/live/flock_life.py, adding the words own / twin / even"""
p='nursery/night/live/flock_life.py'; t=open(p,encoding='utf-8').read()
def put(a,b,n=1):
    global t; assert t.count(a)==n,(t.count(a),a[:90]); t=t.replace(a,b)
put("  dreamK*x     the same in the true rooms","""  own*x        (memory_seat/flock_own.py only, seat of memory, wall 6) the child finds its own speeds while it lives.  Two things are kept: how steady the pushes of the last hour or two were in the brain as a whole (is there anything to learn now?), and for every CELL, over its whole life, how much steadier than the brain it was
               whenever there was something to learn (is this a cell that learns?); a cell of which little is known leans on its part of the brain.   step = rate x way of Adam x (steadiness now / RHO0) x own share of the cell x push / what the link means to childhood
               own+twin: at the door of every new kind it becomes a copy of its fellow (the arm M/2 before it), brain and all, but what its cells had found is wiped      own+even: the cells never find anything, all alike
  dreamK*x     the same in the true rooms""")
put("WORTH = worth() if firm else None\n","""own = many('own')[:, None]; mine = own > 0; even_ = has('even')[:, None]; twin = has('twin').nonzero()[:, 0]; LRA = torch.where(mine, torch.zeros_like(LRA), LRA); WORTH = worth() if firm or bool(mine.any()) else None; RHO0, N0, N1, KEEP, HOUR, TOP = [float(x) for x in os.environ.get('OWN', '.01,30,30,.999,.95,10').split(',')]
sh_ = torch.load('../memory_seat/shapes.pt'); row_, prt_ = sh_['row'].to(DEV), sh_['part'].to(DEV); nr, np_ = int(row_.max()) + 1, int(prt_.max()) + 1; r2p = torch.zeros(nr, dtype=torch.long, device=DEV); r2p[row_] = prt_; rs = lambda x: torch.zeros(M, nr, device=DEV).index_add_(1, row_, x); pp = lambda x: torch.zeros(M, np_, device=DEV).index_add_(1, r2p, x); Ag, Sh = torch.zeros(M, nr, device=DEV), torch.zeros(M, nr, device=DEV); OM, OV, OW = torch.zeros_like(th), torch.zeros_like(th), [0., 0.]; SAID = []
if WORTH is not None: unit = rs((WORTH > 0).float()) / 4; uni = pp(unit); LS = unit.sum(1, keepdim=True); LA = LS * RHO0
def share_():      # of every cell: how much steadier than the brain as a whole
    q = ((pp(Ag) + N1 * uni) / (pp(Sh) + N1 * uni).clamp(min=1e-20)).clamp(min=0)[:, r2p]; return torch.where(even_, torch.ones_like(q), ((Ag + N0 * q * unit) / (Sh + N0 * unit).clamp(min=1e-20)).clamp(min=0))
now_ = lambda: (LA / LS / RHO0).clamp(min=0, max=TOP)
""")
put("    for e_ in range(EP):\n","""    if bool(mine.any()): w3 = OW[1]; pace = own * LR * WORTH * ((WORTH > 0).sum(1, keepdim=True) / (OV / w3 * WORTH ** 2).sum(1, keepdim=True).clamp(min=1e-30)).sqrt() * (now_() * share_()).clamp(max=TOP)[:, row_] if w3 else torch.zeros_like(th)
    for e_ in range(EP):
""")
put("            if firm:\n                dd =","""            if bool(mine.any()):
                dd = torch.where(d.square().sum(1, keepdim=True).isfinite(), d, torch.zeros_like(d)); dd = dd * (20. / (dd.square().sum(1, keepdim=True).sqrt() + 1e-6)).clamp(max=1.); th.sub_(pace * dd)
                if e_ == 0:      # each minute counts once
                    if OW[0]: ag, sk, sh = rs(WORTH * dd * OM / OW[0]), rs(WORTH * dd * dd), share_(); lam_ = now_(); LA.mul_(HOUR).add_((1 - HOUR) * (sh * ag).sum(1, keepdim=True)); LS.mul_(HOUR).add_((1 - HOUR) * (sh ** 2 * sk).sum(1, keepdim=True)); Ag.mul_(KEEP).add_(lam_ * ag / RHO0); Sh.mul_(KEEP).add_(lam_ ** 2 * sk); SAID.append((LA / LS)[:, 0].cpu())
                    OM.lerp_(dd, .03); OW[0] = .97 * OW[0] + .03; OV.lerp_(dd * dd, .01); OW[1] = .99 * OW[1] + .01
            if firm:\n                dd =""")
put("    t0 = time.time(); P = plan(d);","""    if len(twin) and d > 1 and (d - 1) % PER == 0:      # at the door of a new kind: the twin becomes its fellow, all but what its cells had found
        for x in (th, OM, OV, LA, LS, opt.m, opt.v, opt.t, LAST, older, W0, SA, SB): x[twin] = x[twin - M // 2]
        Ag[twin] = 0; Sh[twin] = 0; tail[twin.cpu().numpy()] = tail[(twin - M // 2).cpu().numpy()]
    t0 = time.time(); P = plan(d);""")
put("W = f'night/live/{TAG}'","W = f'../memory_seat/{TAG}'")
put("def exam(n=150, nn=1000,","def exam(n=int(os.environ.get('NOLD', 150)), nn=int(os.environ.get('NNEW', 1000)),")
put("    torch.save(dict(part=d, th=th.cpu(), U2=U2.cpu(), U3=U3.cpu(), arms=ARMS)","    if SAID: print(f'   part {d}: steadiness of the whole brain by the hour, own arms:', ' '.join('%.4f' % float(x) for x in torch.stack(SAID)[:, mine[:, 0].cpu()].mean(0)), f'| {time.time() - t0:.0f} s', flush=True); SAID.clear()\n    torch.save(dict(part=d, th=th.cpu(), arms=ARMS, Ag=Ag.cpu(), Sh=Sh.cpu(), share=share_().cpu() if WORTH is not None else None)")
open('memory_seat/flock_own.py','w',encoding='utf-8',newline='\n').write(t)
import ast; ast.parse(t); print('reads well')
