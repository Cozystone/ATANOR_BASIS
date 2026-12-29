"""(12-30, seat 기억) Which old rooms fall after three days with a new kind: the same ones in every copy that met it, or any?  Reads the lead's day files, writes nothing.   python which_lost.py"""
import sys, os, time
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, DEV = Y.E, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); OP = 1901858568; CH = 'yIL892ADGHKNPRJm'; t0 = time.time(); row = lambda d: torch.cat([d[k].reshape(-1) for k, _ in E.SPEC])[None].to(DEV); SH = (990021, 990022)
def exam(th):
    with torch.no_grad(): return torch.stack([(lambda x: torch.cat([x[k][0] for k in CH]))(Y.lives(E.named(th), [(k, 150) for k in CH], OP, s, True, floors=(.2,))) for s in SH]).mean(0).cpu()
b = exam(E.load(['out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'])); tot = {'c': [], '7': []}; LR = ('.00003', '.0001', '.0002', '.0004')
for run in ('ch_within', 'ch_slow'):
    day = torch.load(f'night/live/{run}/d3.pt', map_location='cpu', weights_only=False)
    for m in range(8):
        d = exam(row(day[m])) - b; k = 'c7'[m // 4]; tot[k].append(d); print(f"{run:9s} met {k} rate {LR[m % 4]:6s} childhood {float(d.mean()):+.3f} | fell most:", ' '.join('%s %+.2f' % (CH[i], d[i]) for i in d.argsort()[:4].tolist()), flush=True)
A = {k: torch.stack(v) for k, v in tot.items()}
for k, v in A.items(): m = v.mean(0); print(f'all eight that met {k}:', ' '.join('%s %+.2f(%d)' % (CH[i], m[i], int((v[:, i] < -.05).sum())) for i in m.argsort()[:6].tolist()), ' (in brackets: in how many of eight it fell by more than .05)')
rk = lambda x: x.argsort(1).argsort(1).float(); al = torch.cat([A['c'], A['7']]); r = torch.corrcoef(rk(al)); same = torch.cat([r[:8, :8][~torch.eye(8, dtype=bool)], r[8:, 8:][~torch.eye(8, dtype=bool)]]).mean(); cross = r[:8, 8:].mean(); print('order of the losses alike: between copies that met the same kind %.2f, between copies that met another %.2f | %.0f s' % (same, cross, time.time() - t0))
