"""(12-30 04:10, seat 기억) The maker's test (maker/w6/hurt.py: rooms nobody measured, real things and real voices among them), for brains of a run of flock_life.py or of pair.py; the memory is wiped only for the brain at birth, so it takes half the time.  The five closed rooms C, E, S, z, l are never opened, nor any kind the run itself lived.
python far.py OUT LIVES DICE FILE[#0,1,..][@FOOD] ...      (#: only these copies)      (FOOD: the copies lived with the gift of a trusted memory sheet)"""
import sys; HU = 'WORK/maker/w6/hurt.py'; OUT, N, DICE, FS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; BR = 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt'; sys.argv = [HU, 'x', BR, str(N), str(DICE), 'all']; FOOD = any('@' in f for f in FS); assert not FOOD or all('@' in f for f in FS)
src = open(HU, encoding='utf-8').read(); __file__ = HU; pre, post = src.split("T = torch.load(ARG[0]")[0], src.split("# real things and real voices", 1)[1].split("if __name__")[0]
if FOOD: a = "import torch, numpy as np, anyroom as Y\n"; assert pre.count(a) == 1; pre = pre.replace(a, "sys.path.append('../na_check'); import gift\n" + a); pre = pre.replace('OP = 1901858568', 'OP = gift.OP')
exec(pre); import re; b0 = E.load([BR]); ths, arm, LIVED = [b0], ['at first'], ''
if FOOD: b0[:, E.OFF['bank.trust'][0]] = float(np.log(.3))
for f in FS:
    some = [int(x) for x in f.split('#')[1].split('@')[0].split(',')] if '#' in f else None; f = f.split('#')[0] + ('@FOOD' if '@' in f else ''); T = torch.load(f.split('@')[0], map_location='cpu')
    if isinstance(T, list): T = dict(th=torch.stack([torch.cat([q[k].reshape(-1) for k in E.OFF]) for q in T]), arms=torch.load(os.path.dirname(f.split('@')[0]) + '/now.pt', map_location='cpu')['arms']); assert all(E.OFF[k][0] == sum(b - a for a, b, _ in list(E.OFF.values())[:i]) for i, k in enumerate(E.OFF))
    
    if some is not None: T = {k: ([v[i] for i in some] if isinstance(v, list) else v[some] if k == 'th' else v) for k, v in T.items()}
    tag = '/'.join(f.split('@')[0].split('/')[-2:])[:-3] + ' ' if len(FS) > 1 else ''; ths.append(T['th'].to(DEV).float())
    if 'arms' in T: arm += [tag + '/'.join(a.split('/')[2:]) for a in T['arms']]; LIVED += ''.join(a.split('/')[0] for a in T['arms'])
    else: arm += [f'{tag}{n} {s:.1e}' for n, s in zip(T['name'], T['step'])]; LIVED += T['kinds']
th = torch.cat(ths); M = len(th); G = list(dict.fromkeys(arm)); sel = {g: [i for i, a in enumerate(arm) if a == g] for g in G}; exec("# real things" + post.split('\n', 1)[0] + '\n' + post.split('\n', 1)[1])
ROOMS = [k for k in 'BTMV()<>Xxoih0134567cdefjknpqrstvwUO@+&' if k not in LIVED + CH + 'CESzl']; assert not set(ROOMS) & set('CESzl'); print(time.strftime('%F %T'), FS, 'copies', {g: len(sel[g]) for g in G}, 'lives', N, 'dice', DICE, 'lived', ''.join(sorted(set(LIVED))), 'rooms', ''.join(ROOMS), flush=True); D, names, t0 = [], [], time.time(); live = lambda m, k, z: Y.lives(E.named(th[m:m + 8]), [(k, N)], OP, DICE, True, reset=z, floors=(.2,))[k][0]
for k in ROOMS:
    try: a = torch.cat([live(m, k, False) for m in range(0, M, 8)]).cpu(); b = float(live(0, k, True)[0]) if False else float(Y.lives(E.named(th[:1]), [(k, N)], OP, DICE, True, reset=True, floors=(.2,))[k][0][0])
    except Exception as e: print(k, 'cannot be lived here:', repr(e)[:120], flush=True); continue
    if float(a[0]) - b <= .08: print(f'{k} at first {float(a[0]):.3f} (memory wiped {b:.2f}): memory did not help here, left out', flush=True); continue
    names.append(k); D.append(a - a[0]); print(f'{k} at first {float(a[0]):.3f} (memory wiped {b:.2f}) |', ' | '.join(f'{float(D[-1][sel[g]].mean()):+.3f}' for g in G[1:]), f'| {time.time() - t0:.0f} s', flush=True)
D = torch.stack(D); torch.save(dict(D=D, names=names, arm=arm), f'../memory_seat/{os.path.basename(OUT)}.pt'); print(f'mean over {len(names)} rooms {"".join(names)} (~ over copies); worst rooms')
for g in G[1:]: d = D[:, sel[g]]; m = d.mean(1); o = m.argsort()[:5]; print(f'  {g:26s} {float(d.mean()):+.4f}~{float(d.mean(0).std() / len(sel[g]) ** .5) if len(sel[g]) > 1 else 0:.4f}  copies', ' '.join('%+.3f' % v for v in d.mean(0)), '| worst', ' '.join('%s%+.2f' % (names[i], m[i]) for i in o), flush=True)
print('%.0f s' % (time.time() - t0))
