# (lead, 12-30 12:52)  compiles the whole lesson of dose_own.py ; then lives 256 visits a birth in the new house on the processor and looks at what was written down
import ast, os, sys; os.environ.update(KEEP='1', CUTS='oooooooo', CPU='1', CUDA_VISIBLE_DEVICES='-1')
T = open('night/calm/dose_led.py', encoding='utf-8').read(); s = open('night/calm/dose_own.py', encoding='utf-8').read(); b = [n.value.value for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'b_'][0]
g = {}; exec(T[:T.index('exec(compile(S_')], g); exec(b, g); compile(g['S_'], 'S_', 'exec'); assert "c == 'o'" in g['S_'] and 'how_shown' in s; print('whole lesson compiles')
sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', '../memory_seat', '../na_check']; sys.argv = ['x', '-']; from pathlib import Path
os.environ.update(GIFTDIR='food_gift', FOOD='0'); import torch, gift, plain_5 as J, anyroom as Y, infant2 as I, how_shown as HS; torch.set_num_threads(6); OP, A, D, K = 1901858568, I.A, I.D, I.K; HS.open_the_door(Y, Path('fast9'))
q = J.load([f'out/snap/one5_yIL892ADGHKNPRJm_{x}_u300.pt' for x in (4286, 4283, 4284, 4285)])
LOG = []; old = HS.lead
def lead(*a): x, l = old(*a); LOG.append(l.clone()); return x, l
Y.LEAD = lead
for room in '㋝㋞㋟':
    LOG.clear(); out, Z = Y.lives(q, [(room, 256), ('y', 32)], OP, 7, act=True, rec=True); X, a, mk = Z[0], Z[1], Z[5].bool(); led = torch.stack(LOG).view(64, 4, 288).permute(1, 0, 2); cell = X[..., 34 + D + A:34 + D + 2 * A].sum(-1); al = mk[:, 1:]; was = led[:, :-1]
    print(room, 'cells of her own act after a led look %.2f, after her own %.2f ; after a led look touched-place cells %.2f' % (float(cell[:, 1:][al & was].mean()), float(cell[:, 1:][al & ~was].mean()), float(X[..., 34 + D:34 + D + A].sum(-1)[:, 1:][al & was].mean())), '| in the old room led %d' % int(led[..., 256:].sum()))
    lam = X[..., :256, 33] > .5; rise = lam & ~torch.cat([torch.zeros_like(lam[:, :1]), lam[:, :-1]], 1); nth = rise.int().cumsum(1); w = lam & (nth >= 3) & (nth % 2 == 1) & mk[..., :256]; print('   looks that teach %s, of them led %d ; covered looks not taught and not led %d ; led looks in all %.2f' % ([round(float(x), 3) for x in w.float().mean((1, 2))], int((w & led[..., :256]).sum()), int((lam & mk[..., :256] & ~w & ~led[..., :256]).sum()), float(led[..., :256].float().mean())), '| first own look a cover right', {k: [round(float(x), 2) for x in v[0]] for k, v in out.items()})
