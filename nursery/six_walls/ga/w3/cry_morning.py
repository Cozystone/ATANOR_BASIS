"""cry_morning.py (ga, 12-30 05:18) : two of the same child, two yesterdays that brought exactly the same things at the same moments.  To one they came because it called ; to its twin they came whatever it did (seat speech's yoked life, mouth/cry.py).      processor only
   The next morning: memory emptied (the same newborn memory, no name kept), the same room, the same dice for both.  WARM looks at home with the mouth still, so that both hear the names afresh ; then as life goes, now within reach and now in arms ; nobody ever comes and nothing is learnt.   Who calls?
   Only the six numbers of the mouth went over the night.  wiped: the first twin with the six numbers it was born with.
   python cry_morning.py FILE.pt WARM LOOKS SEED      FILE: what cry_break.py kept (cry_home_SEED_TAG.pt)"""
import os, sys; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; FILE, WARM, T, SEED = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); ME = 'WORK/mouth/'; sys.path.insert(0, ME); sys.stdout.reconfigure(encoding='utf-8'); sys.argv = ['x', 'c', '1']; import home_mouth as H; sys.argv = ['x']; import torch, mouth as M; from voice6 import Voice; torch.set_grad_enabled(False); torch.set_num_threads(4)
FILE = FILE if os.path.exists(FILE) else FILE.replace('cry_home_31_plain', 'cry2_home_31_all'); K = torch.load(FILE, map_location='cpu', weights_only=False); row = K['row']; B_, b_ = int(os.environ.get('BLOCK', 40)), int(os.environ.get('NTH', 0)); th = {G: K['voice']['th'][slice(*row[G])][b_ * B_: (b_ + 1) * B_] for G in ('heard', 'yoked')}; N = len(th['heard']); born = torch.zeros(N, 6); born[:, 0] = Voice.QUIET; WHO = {'called and it came': th['heard'], 'it came whatever it did': th['yoked'], 'wiped': born}; GW = [M.P[k].float() for k in M.P if k.startswith('gate')][:2]; R = {}
for who, six in WHO.items():
    g, gm = torch.Generator().manual_seed(SEED), torch.Generator().manual_seed(SEED + 1); w = H.Home(N, g, plan='train'); w.breath = 0.; w.haz = 1 / 30; w.st = tuple(torch.zeros_like(x) for x in M.J.fresh(1, N, opts=M.OP)); m = Voice(N, 1, 'cpu', 0.); m.th = six.clone(); m.learns[:] = 0.; gain = torch.zeros(N); c = {k: [torch.zeros(N), torch.zeros(N)] for k in ('arms', 'hungry', 'full', 'reach', 'first')}; seen = torch.zeros(N)
    for t in range(WARM + T):
        food0 = w.food.clone(); w.sense(); w.food = food0
        if t < WARM: w.held[:] = False; w.mob[:] = True
        w.list[:] = False; v, y = m.look(w.st[0][0].float(), *GW, w.lg, w.look, w.felt, w.snd, w.store, gain, gm, mute=torch.full((N,), t < WARM)); held, b = w.held.clone(), w.store.clone(); gain = w.step(v[:, 0], y[:, 0])
        if t >= WARM:
            said = (v[:, 0] > 0).float(); a = held.float()
            for k, on in (('arms', a), ('hungry', a * (b < .4)), ('full', a * (b > .7)), ('reach', 1 - a), ('first', a * (b < .4) * (seen < 8))): c[k][0] += said * on; c[k][1] += on
            seen += a * (b < .4)
    R[who] = c
f = lambda x: float(x[0].sum() / x[1].sum().clamp(min=1)); one = lambda x: x[0] / x[1].clamp(min=1)
print(f'{os.path.basename(FILE)} | {N} pairs, the next morning, memory emptied, the same room and dice for both, nobody comes, nothing is learnt | {WARM} looks with the mouth still, then {T} | calls a look')
for who, c in R.items(): print(f"  {who:26s} in arms and hungry {f(c['hungry']):.3f} (its first eight such looks {f(c['first']):.3f}) | in arms and full {f(c['full']):.3f} | within reach {f(c['reach']):.3f}")
a, b = one(R['called and it came']['hungry']), one(R['it came whatever it did']['hungry']); ok = (R['called and it came']['hungry'][1] > 0); print(f"  pair by pair (hungry, in arms): the one whose calls had brought it calls more in {int((a > b)[ok].sum())} of {int(ok.sum())} pairs, the same in {int((a == b)[ok].sum())}")
