"""(12-30, seat 기억) Where do the two branches of learn() in twenty2.py part, when SLOW is as long as the span?"""
import sys, os
SCR = 'WORK'; os.chdir(SCR + '/nursery'); sys.dont_write_bytecode = True
os.environ.update(KINDS='c,7', GB='3', SLOW='0', AGAIN='0', PYTHONDONTWRITEBYTECODE='1'); os.environ.pop('LRS', None); os.environ.pop('RESUME', None)
src = open('night/live/twenty2.py', encoding='utf-8').read().split('\n'); cut = next(i for i, x in enumerate(src) if x.startswith('brain = lambda'))
sys.argv = ['twenty2', '../../../memory_seat/t', '1', '1024', '512', '.0002', '1', '5', 'out/snap/sib1_yIL892ADGHKNPRJm_4286_u24.pt']; N = {'__name__': 'read'}; exec(compile('\n'.join(src[:cut]), 'twenty2_top', 'exec'), N)
torch, np, E, DEV = N['torch'], N['np'], N['E'], N['DEV']; from multiprocessing.connection import Listener; import subprocess
pipe = r'\\.\pipe\memory_seat_%d' % os.getpid(); hear = Listener(pipe, family='AF_PIPE', backlog=2); ps = [subprocess.Popen([sys.executable, 'night/live/walker2.py', pipe, str(m), '77']) for m in range(2)]; C = {}
for _ in range(2): c = hear.accept(); C[c.recv()] = c
CH = N['CHILD']; kinds = [CH[(i // 2) % 16] if i % 2 else 'c7'[(i // 2) % 2] for i in range(12)]
for m in range(2): C[m].send(({k: v[m].cpu().numpy() for k, v in E.named(N['th']).items()}, kinds))
L = np.stack([C[m].recv()[0] for m in range(2)]); [C[m].send(None) for m in range(2)]; [q.wait() for q in ps]
seen = []; push0, step0 = E.push, E.Adam.step
def push_(*a, **k): d = push0(*a, **k); seen.append(('push', [None if x is None else (x.clone() if torch.is_tensor(x) else x) for x in a[1:]], {q: (v.clone() if torch.is_tensor(v) else v) for q, v in k.items()}, d.clone())); return d
E.push = push_
def go(slow): seen.clear(); N['opt'] = E.Adam(N['th']); N['g'].manual_seed(3); N['learn'].run = None; N['SLOW'] = slow; t0 = N['th'].clone(); N['learn'](L[:, :768]); r = list(seen); N['th'].copy_(t0); return r
A, B = go(0), go(512.); names = 'X a lp adv ret felt mk hand last EL EW opts'.split()
for i, (x, y) in enumerate(zip(A, B)):
    out = [f'{n}:{float((p.float() - q.float()).abs().max()):.1e}' for n, p, q in zip(names, x[1], y[1]) if torch.is_tensor(p) and p.shape == q.shape] + [f'{n}: shapes {tuple(p.shape)} {tuple(q.shape)}' for n, p, q in zip(names, x[1], y[1]) if torch.is_tensor(p) and p.shape != q.shape]
    print('push', i, '| largest difference in what goes in:', ' '.join(out), '| settings', x[2], y[2], '| the pushes agree %.4f, lengths %.3f %.3f' % (float(torch.nn.functional.cosine_similarity(x[3], y[3], 1).mean()), float(x[3].norm()), float(y[3].norm())))
