"""(12-30, seat 기억; a quick look to choose a step size, not a verdict)  How far may the links move after ONE visit, when nothing is written down, against one night that goes through the whole day?
A day here = VIS visits of 64 looks: every second one in the never-lived kind NEW, the others in the kinds of childhood in turn.  No notebooks, no store.  Simplification: every visit begins with an empty mind (in the real life the mind runs on).
stream: after every visit one push on that visit alone.  Surprises weighed either within that visit (own, as learn_many does) or against a slow running mean and spread (run).
night : the same amount of life lived by the brain of the morning, then 4 x 4 pushes over all of it, as days.py does.
python stream_step.py stream|night VIS NEW SECONDS"""
import sys, os, time
MODE, VIS, NEW, SEC = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]); os.chdir('WORK/nursery'); sys.dont_write_bytecode = True
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'tmp']; sys.argv = ['x', '-']
import torch, anyroom as Y
E, J, DEV = Y.E, Y.J, Y.DEV; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
OP = 1901858568; CHILD = 'yIL892ADGHKNPRJm'; F = 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt'; f = lambda x: ' '.join('%.2f' % float(v) for v in x)
RATES = [3e-5, 1e-4, 3e-4, 1e-3]; WAYS = ['own', 'run']; M = 8 if MODE == 'stream' else 4
th = E.load([F] * M); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); g = torch.Generator(device=DEV).manual_seed(11); torch.manual_seed(11)
LR = torch.tensor([r for _ in WAYS for r in RATES] if MODE == 'stream' else [3e-4, 1e-3, 3e-4, 1e-3], device=DEV)[:, None]; RUN = torch.tensor([w == 'run' for w in WAYS for _ in RATES], device=DEV).view(-1, 1, 1) if MODE == 'stream' else None
def exam():
    with torch.no_grad(): b = Y.lives(E.named(th), [(k, 150) for k in CHILD] + [(NEW, 400)], OP, 515002, True, floors=(.2,))
    return torch.stack([b[k][0] for k in CHILD]), b[NEW][0]
def tell(n, base):
    o, z = exam(); print(f'{time.time() - t0:5.0f} s | visits {n:4d} | childhood {f(o.mean(0))} | worst fall {f((o - base[0]).amin(0))} | new kind {NEW} {f(z)} (start {f(base[1])})', flush=True); return o, z
t0 = time.time(); base = exam(); names = [f'{w}:{r:g}' for w in WAYS for r in RATES] if MODE == 'stream' else [f'night:{float(r):g}' for r in LR[:, 0]]
print(time.strftime('%F %H:%M'), MODE, 'copies', names, '| childhood', f(base[0].mean(0)), '|', NEW, f(base[1]), flush=True)
kind = lambda t: NEW if t % 2 == 0 else CHILD[(t // 2) % 16]
if MODE == 'night':
    n = VIS // 2; plan = [(NEW, n)] + [(k, n // 16) for k in CHILD]
    with torch.no_grad(): Z = Y.lives(E.named(th), plan, OP, 88000001, act=True, floors=(.2,), T=64, rec=True)[1]
    print('lived', round(time.time() - t0), 's', flush=True); E.learn_many(th, opt, [Z], g, opts=opts, gams=[.95], lr=LR, epochs=4, parts=4, cuts=[2]); tell(VIS, base)
else:
    rm, rs = torch.zeros(M, 1, 1, device=DEV), torch.zeros(M, 1, 1, device=DEV); marks = {VIS // 8, VIS // 4, VIS // 2, VIS}; s2 = lambda x: x.sum((1, 2), keepdim=True)
    with torch.no_grad():
        for t in range(1, VIS + 1):
            Z = Y.lives(E.named(th), [(kind(t), 1)], OP, 77000000 + t, act=True, floors=(.2,), T=64, rec=True)[1]; X, a, LP, VV, R, mk, _, hand, DT, FE = Z
            adv = E.gae(R, VV, mk, .95, .95, DT); m = (mk & 1).float(); c = s2(m).clamp(min=1); mu = s2(adv * m) / c; va = s2((adv - mu) ** 2 * m) / c
            q = .02 if t > 50 else 1 / t; rm = (1 - q) * rm + q * mu; rs = (1 - q) * rs + q * (va + (mu - rm) ** 2)      # slow mean and spread over about fifty visits
            ad = torch.where(RUN, (adv - rm) / (rs.sqrt() + 1e-6), (adv - mu) / (va.sqrt() + 1e-6)); last = torch.zeros(*a.shape, E.XL, device=DEV); last[:, 1:] = X[:, :-1, :, :24]; last *= ((opts & E.AFTER) > 0).view(M, 1, 1, 1); EL, EW = E.gone(DT, opts)
            opt.step(th, E.push(th, X, a, LP, ad, adv + VV, FE, mk, hand, last, EL, EW, opts), LR)
            if t in marks: tell(t, base)
            if time.time() - t0 > SEC: tell(t, base); print('stopped by the clock'); break
print('pushes thrown away', opt.bad.int().tolist(), '| peak GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), '| seconds', round(time.time() - t0))
