"""(12-30 06:08, seat 기억; on the card) called_where.py: all that a day costs of coming-when-called sits in the links of the core (cell.*): with those put back to birth the call is whole again (.31 -> .73).  What does putting them back cost of what the day has taught?  Exam of night/live/flock_life.py (empty memory, never-seen rooms, the same for all): birth ; every copy whole ; its core put back ; only its core.
   python cell_back.py SHEET N BIRTH FILE[#0,1,..] ..       GROUP=cell"""
import sys, os; SHEET, N, BIRTH, FILES = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]; os.chdir('WORK/nursery'); sys.dont_write_bytecode = True; sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live']; sys.argv = ['x', '-']; FOOD = os.environ.get('FOOD') == '1'
if FOOD: sys.path.append('../na_check'); import gift
import math, time, torch, anyroom as Y
for x in os.environ.get('ROOMFILES', '').split(','): x and __import__(x)
E, J, DEV = Y.E, Y.J, Y.DEV; torch.set_grad_enabled(False); torch.cuda.set_per_process_memory_fraction(2.2 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30)); t0 = time.time(); OP = gift.OP if FOOD else 1901858568; CHILD, NEW = 'yIL892ADGHKNPRJm', os.environ.get('NEWK', 'kprw'); assert not set(NEW + CHILD) & set('CESzl'); G = os.environ.get('GROUP', 'cell').split(','); PUT = torch.zeros(1, E.SIZE, dtype=torch.bool, device=DEV)
for k, (a, b, z) in E.OFF.items():
    if k.split('.')[0] in G: PUT[:, a:b] = True
birth = E.load([BIRTH]); rows, names = [birth], ['birth']
for f in FILES:
    p, _, w = f.partition('#'); x = torch.load(p, map_location='cpu', weights_only=False); x = x if isinstance(x, list) else [x]
    for i in ([int(c) for c in w.split(',')] if w else range(len(x))): t = E.one(E.widened(x[i]) if hasattr(E, 'widened') else x[i]).to(DEV)[None]; rows += [t, torch.where(PUT, birth, t), torch.where(PUT, t, birth)]; names += [f'{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}#{i} whole', f'   {",".join(G)} as at birth', f'   only {",".join(G)} changed']
th = torch.cat(rows)
if FOOD: th[:, E.OFF['bank.trust'][0]] = math.log(.3)
def exam(t): x = Y.lives(E.named(t[None]), [(k, N) for k in CHILD] + [(k, 4 * N) for k in NEW], OP, SHEET, True, floors=(.2,)); return torch.stack([x[k][0] for k in CHILD])[:, 0], torch.stack([x[k][0] for k in NEW])[:, 0]
print(time.strftime('%H:%M'), 'sheet', SHEET, 'lives', N, 4 * N, '| links put back', int(PUT.sum()), 'of', E.SIZE); b = None
for t, n in zip(th, names): c, w = exam(t); b = (c, w) if b is None else b; print(f'{n:34s} childhood {float(c.mean()):.3f} ({float((c - b[0]).mean()):+.3f}) worst ' + ' '.join(f'{CHILD[i]}{float((c - b[0])[i]):+.2f}' for i in (c - b[0]).argsort()[:3]) + ' | ' + ' '.join(f'{k} {float(w[i]):.3f} ({float(w[i] - b[1][i]):+.3f})' for i, k in enumerate(NEW)), flush=True)
print('%.0f s' % (time.time() - t0))
