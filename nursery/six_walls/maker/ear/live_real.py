"""seat maker, 12-30, walls 4 and 1: do copies of the child, whose links change while they live, come to use real senses better by living with them?  And what does it cost of the old?
Four differently born brains go on living.  Half of every stretch is spent in rooms 8 and 9 with real things (10,000 films) and real voices (words and people the exam never uses), the other half in the sixteen rooms of childhood as before (or not: OLD=0).
Exam, empty memory, before and on the way: the same rooms with films, words and people never met (real 9: goes to the one called; real 8: goes to the one that feeds), painted rooms 9 and 8, and all childhood rooms.
python live_real.py TAG UPS LIVES DICE BRAINS(,) EYE EAR          env STEP=1e-4 OLD=.5 EVERY=25"""
import sys, os, time; ARG = sys.argv[1:]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', HERE, HERE + '../eye']; sys.argv = ['x', '-']
import torch, numpy as np, anyroom as Y      # what eye and ear make of films and sayings was written down by keep_codes.py
torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); torch.set_grad_enabled(False)
E, I, J, DEV = Y.E, Y.I, Y.J, Y.DEV; OP = 1901858568; TAG, UPS, B, DICE, FILES, EYE, EAR = ARG[0], int(ARG[1]), int(ARG[2]), int(ARG[3]), ARG[4].split(','), ARG[5], ARG[6]; STEP, OLD, EVERY = float(os.environ.get('STEP', 1e-4)), float(os.environ.get('OLD', .5)), int(os.environ.get('EVERY', 25)); CHILD = 'yIL892ADGHKNPRJm'; M = len(FILES)
def films(tag): q = np.load(HERE + f'../eye/codes_{tag}{EYE}.npz'); return torch.from_numpy(q['z']).to(DEV).float(), torch.from_numpy(q['l']).to(DEV).amin(1)
FL = {False: films('l2_'), True: films('e2_')}; Q = np.load(HERE + f'codes_{EAR}.npz'); W_, ex, quiet, zc = (torch.from_numpy(Q[k]) for k in ('word', 'ex', 'quiet', 'z'))
def table(hid):      # word x saying x 8
    ok = (ex & quiet) if hid else (~ex & ~quiet); rows = [r for w in W_[ok].unique() if len(r := torch.where((W_ == w) & ok)[0]) >= 5]; C = torch.zeros(len(rows), max(map(len, rows)), 8)
    for i, r in enumerate(rows): C[i, :len(r)] = zc[r]
    return C.to(DEV), torch.tensor([len(r) for r in rows], device=DEV)
VO = {False: table(False), True: table(True)}
def real(k):
    class R(I.WORLDS[k]):
        def start(s):
            super().start(); h = bool(s.hid); s.Z, L = FL[h]; T = s.Z.shape[2]; near = 4 if h else 2; s.near = near; good = torch.where(L >= (12 if h else 6))[0]; s.one = s.r(s.n) < .5 if not h else torch.ones(s.n, dtype=torch.bool, device=DEV); f = good[s.ri(len(good), s.n, 3)]; s.f3 = torch.where(s.one[:, None], f[:, :1].expand(-1, 3), f); s.end = torch.where(s.one[:, None], L[s.f3[:, :1]].expand(-1, 3), L[s.f3]).clamp(max=T - 1); s.at = torch.minimum((s.r(s.n, 1).expand(-1, 3) * (s.end + 1)).long(), s.end); s.stay = torch.zeros_like(s.stay)
            if k == '9': s.C, s.nc = VO[h]; s.word = torch.rand(s.n, len(s.nc), generator=s.g, device=DEV).argsort(1)[:, :3]
        def sense(s):
            x = (s.at + s.ri(2 * s.near + 1, s.n, 1).expand(-1, 3) - s.near).abs(); s.at = torch.where(x > s.end, 2 * s.end - x, x).clamp(min=0); s.base = s.Z[s.f3, torch.arange(3, device=DEV)[None], s.at]; met = s.met.clone() if k == '9' else None; super().sense()
            if k == '9': on = (s.sound.abs().sum(1) > 0).float(); said = torch.where(s.lamp > 0, (s.role == 0).float().argmax(1), met).clamp(min=0); w = s.word[s.i, said]; s.sound = 1.4 * s.C[w, (s.r(s.n) * s.nc[w]).long()] * on[:, None]
    return R
I.WORLDS['('], I.WORLDS[')'] = real('9'), real('8'); I.FLOOR['('] = I.FLOOR[')'] = .5
def exam(th, n=1200, m=120):
    a = Y.lives(E.named(th), [('(', n), (')', n // 3), *((k, m) for k in CHILD)], OP, 7171, True, floors=(.2,)); old = torch.stack([a[k][0] for k in CHILD]); return a['('][0], a[')'][0], old
th = E.load([f'out/snap/{f}.pt' for f in FILES]); th0 = th.clone(); opt = E.Adam(th); opts = torch.full((M,), OP, dtype=torch.int32, device=DEV); torch.manual_seed(DICE); g = torch.Generator(device=DEV).manual_seed(DICE); t0 = time.time(); f = lambda x: ' '.join(f'{float(v):.3f}' for v in x); n_ = int(B * (1 - OLD)); plan = [('(', n_ * 2 // 3), (')', n_ - n_ * 2 // 3)] + ([(k, int(B * OLD) // 16) for k in CHILD] if OLD else [])
print(time.strftime('%F %T'), ARG, 'step', STEP, 'old', OLD, 'words to live with', len(VO[False][1]), 'in the exam', len(VO[True][1]), '| card', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True); first = None
for u in range(UPS + 1):
    if u % EVERY == 0:
        a, b, old = exam(th); first = first or (a, b, old); d = (old - first[2]).mean(1); print(time.strftime('%T'), f'{u:4d} | {u * B * 64 / 86400:7.1f} days of looks a brain | real 9 {f(a)} mean {float(a.mean()):.3f} | real 8 {f(b)} mean {float(b.mean()):.3f} | childhood {float(old.mean()):.3f} ({float((old - first[2]).mean()):+.3f}), worst', ' '.join(f'{CHILD[i]}{float(d[i]):+.2f}' for i in d.argsort()[:3]), f'| {time.time() - t0:.0f} s', flush=True)
        torch.save([{k: v[m].clone().cpu() for k, v in E.named(th).items()} for m in range(M)], HERE + f'lived_{TAG}.pt')
    if u < UPS: _, Z = Y.lives(E.named(th), plan, OP, DICE * 100000 + u, act=True, floors=(0., .2), rec=True); E.learn(th, opt, Z, g, opts=opts, lr=STEP, epochs=int(os.environ.get('EPOCHS', 2)), cuts=1); del Z
