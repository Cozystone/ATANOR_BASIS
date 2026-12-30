"""grow_eye.py TAG STEPS VISITS LR SEED (12-30 10:24, speech): THE LESSON ALONE.  No reward, no choice of hers: touches at random in my homes of kinds, and after every VISITS homes the lesson of lesson_names.py moves her three eyes ; all other links stand still.  A ceiling and a price: does hearing names teach her eye what is the same, so that FOOD is known sooner too (kinds_exam.py afterwards) ?
arms: env ARMS='빛:name 꼴:name 막:name 빛:taste' ; births BIRTHS='4286 4283 4284 4285' ; every birth lives every arm.  Kept: mouth/eye_TAG_d{step}.pt, lists of the links of all copies (births inside arms)."""
import os, sys, time, math; S_ = 'WORK/'; TAG, STEPS, VIS, LR, SEED = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]); E_ = os.environ.get; os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; os.chdir(S_ + 'nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.path += ['../mouth/rooms', '../mouth']; sys.argv = ['x', '-']
import torch, plain_5 as J, infant2 as I, kinds_room as KR, lesson_names as LN; torch.set_num_threads(int(E_('TH', 2)))
ARMS = [x.split(':') for x in E_('ARMS', '빛:name 꼴:name 막:name 빛:taste').split()]; B = E_('BIRTHS', '4286 4283 4284 4285').split(); born = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{b}_u300.pt' for b in B]); KEEP = [int(x) for x in E_('KEEP', '0,3,10,30,100').split(',')]
P = [{k: torch.nn.Parameter(born[k].clone()) for k in LN.EYES} for _ in ARMS]; opt = torch.optim.Adam([v for p in P for v in p.values()], lr=LR); g = torch.Generator().manual_seed(SEED); M = len(B); n = M * VIS
def day(letter):      # random touches in VIS new homes a birth: what E.push would be given
    w = I.WORLDS[letter](n, g, False); w.floor = 0.; w.harm = 0.; w.store = torch.full((n,), .6); X = []; felt = torch.zeros(n, 17)
    for _ in range(64): w.sense(); look = w.look.clone(); X.append(torch.cat([look.flatten(1), w.sound, w.store[:, None], w.lamp[:, None], felt], 1)); a = torch.randint(0, 3, (n,), generator=g); w.step(a); felt = J.felt_of(look, a, a, w.savour, torch.ones(n))
    return torch.stack(X).view(64, M, VIS, 51).transpose(0, 1).contiguous()
def halves(p): return ' '.join('%.2f' % float(((p[k][:, :, 4:] ** 2).sum((1, 2)) / (p[k][:, :, :4] ** 2).sum((1, 2))).sqrt().mean()) for k in LN.EYES)
def keep(u): torch.save([{k: (P[a][k][m].detach().clone() if k in P[a] else born[k][m].clone()) for k in born} for a in range(len(ARMS)) for m in range(M)], S_ + f'mouth/eye_{TAG}_d{u}.pt')
print(f'{time.strftime("%H:%M:%S")} arms {ARMS} births {B} {VIS} homes a step, Adam {LR} | at birth last half over first half in {LN.EYES}: {halves(P[0])}', flush=True); t0 = time.time(); keep(0)
for u in range(1, STEPS + 1):
    ls = []
    for a, (L, T) in enumerate(ARMS): X = day(L); l = LN.lesson(P[a], X, name=float('name' in T), taste=float('taste' in T)); l.sum().backward(); ls.append(l.detach())
    opt.step(); opt.zero_grad()
    if u in KEEP or u == STEPS: keep(u)
    if u in (1, 2, 3, 5, 10, 20, 30, 50, 70, 100, 150, 200) or u == STEPS: print(f'{u:4d} ({u * VIS} homes) | ' + ' | '.join(f'{L}:{T} error {float(ls[a].mean()):.3f} halves {halves(P[a])}' for a, (L, T) in enumerate(ARMS)) + f' | {time.time() - t0:.0f} s', flush=True)
