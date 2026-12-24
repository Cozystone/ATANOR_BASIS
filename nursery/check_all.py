"""The one-minute check of all living wiring (24 December 23:45). Everything on the processor, nothing is written, no grown brain is needed.
   python check_all.py          all parts side by side, one line each, exit code 1 if any fails
   python check_all.py NAME     one part alone
 read     every living file can be read by python
 stroke   the infant (being.py): living beat by beat = the whole life at one stroke; cells that carry the matrix = cells that carry the lessons;
          with the habit cut off it is net cells to the last act, with the organ cut off net corr; and the check itself can fail
 births   one update: a birth taught alone = the same birth taught beside another
 organ    the organ inside the infant (cells.py) = the organ on the workbench (organ42.py), beat by beat through three rooms, and the price every guess is given at night
 homes    a flock with two homes is refused, not reared silently in the first one's home
 plain    what a being gets that learns nothing (the level to print beside a score)
 exam     the same exam twice gives the same numbers"""
import os, sys, time, subprocess, re
LIVING = 'being broad cells cells2 day drawrooms ears flock g3 holdout infant2 infant3 laws long_b nursery oneback onelife organ28 organ35 organ37 organ38 organ39 organ40 organ41 organ42 recall recall_why rooms2 rooms3 rooms4 roomsE roomsK roomsQ roomsV roomsW roomsW2 roomsX ruler2 turnrooms who'.split()
PARTS = 'read stroke births organ homes plain exam'.split()


def read():
    import ast; bad = []
    for f in LIVING:
        try: ast.parse(open(f + '.py', encoding='utf-8').read())
        except Exception as e: bad.append(f'{f}: {e}')
    return not bad, f'{len(LIVING)} files' + (' BUT ' + '; '.join(bad) if bad else '')


def infant():
    sys.argv = ['x', 'none']; import torch; torch.set_num_threads(4); import being as B; return torch, B


def stroke():
    out = subprocess.run([sys.executable, 'being.py', 'check'], env={**os.environ, 'N': '16'}, capture_output=True, text=True).stdout; num = [[float(x) for x in q.split(',')] for q in re.findall(r'\[([^\]]*)\]', out)]
    if len(num) < 5: return False, 'the check did not run'
    worst, mute = max(max(q) for q in num[:3]), min(max(q) for q in num[3:5]); same = out.count('same acts True') + out.count('same acts: True') + out.count('same acts, True'); n = len(re.findall(r'same acts:? True', out)); return worst < 2e-3 and mute > 1e-2 and n == 3, f'largest difference {worst:.0e} | with one memory silent {mute:.2f} | same acts {n} of 3'


def births():
    torch, B = infant(); g = lambda s: torch.Generator(device=B.DEV).manual_seed(s); p = B.stack([1, 2]); Z = B.live('duo', p, [{'A': 6, 'U': 6}] * 2, g(1), act=True); one = {k: v[:1].clone() for k, v in p.items()}
    B.learn('duo', p, B.F.Adam(p), Z, g(2)); B.learn('duo', one, B.F.Adam(one), [z[:1] for z in Z], g(2)); d = max((p[k][:1] - one[k]).abs().max().item() for k in p); new = B.stack([1]); moved = max((one[k] - new[k]).abs().max().item() for k in one); return d < 1e-4 and moved > 1e-3, f'largest difference in any weight {d:.0e} (the update itself moved up to {moved:.0e})'


def organ():
    os.environ.update(NOV='1', WAKE='.4', REST='64', TR='16', SPAN='1,1024', UNIT='feel', PAGE='1', NIGHT='96', N='6'); sys.argv = ['x', '78', 'life']; import torch, day; torch.set_num_threads(4); import organ42 as O; sys.argv = ['x', 'none']; import cells as C
    day.R, day.BT = 3, 96; w = day.Day(6, torch.Generator().manual_seed(7), False); ask0, write0, night0 = O.Memory.ask, O.Memory.write, O.night; st = dict(mem=None, c=None, heard=0., voice=0., price=0., nights=0); wrong = lambda e: e[..., 2] ** 2; size = list(O.SZ.values())
    def ask(s, u, t=None):
        a = ask0(s, u, t)
        if t is not None:
            if st['c'] is None: st['mem'] = s; st['c'] = C.Cells(s.pk.clone(), s.span.clone(), size, O.C, 4)
            c = st['c']; st['heard'] = max(st['heard'], (c.ask(u, t) - a).abs().max().item()); st['voice'] = max(st['voice'], (c.L - s.L).abs().max().item())
        return a
    def write(s, j, on, y, t):
        x = write0(s, j, on, y, t)
        if s is st['mem'] and s.u.shape[1] == 3: st['c'].write(torch.nn.functional.one_hot(j, 3).float() * on[:, None], y, wrong, t)
        return x
    def night(mem, sc, g):
        line = sc.line(); a = O.relive(O.Memory(mem.pk, mem.span), line); b = C.relive(C.Cells(mem.pk, mem.span, size, O.C, 4), line, wrong); st['price'] = max(st['price'], (a - b).abs().max().item() / max(1., a.abs().max().item())); st['nights'] += 1; night0(mem, sc, g); c = st['c']
        for k in C.Cells.PARTS: setattr(c, k, getattr(mem, k).clone())
        c.sim = None
    O.Memory.ask, O.Memory.write, O.night = ask, write, night; O.walk(w, 3 * 96 + 40, 78, sleep=True); return max(st['heard'], st['voice'], st['price']) < 1e-3 and st['nights'] == 3, f'what is heard {st["heard"]:.0e}, voices {st["voice"]:.0e}, prices given in {st["nights"]} nights {st["price"]:.0e}'


def homes():
    torch, B = infant(); p = B.O.stack([1, 2])
    try: B.O.live('cells', p, [{'U': 4}, {'A': 4}], torch.Generator(device=B.DEV).manual_seed(1), act=True); return False, 'two homes went through'
    except AssertionError: return True, 'refused'


def plain():
    torch, B = infant(); import laws as Lw, infant2 as I; I.Base.floor = .2; res = {}
    for k, f in dict(measure=dict(when=Lw.NONE, att=Lw.MEAS, turn=0, cross=0), two_measures=Lw.NEW['two_measures'], odd_one=Lw.NEW['odd_one']).items():
        n = 2000; w = Lw.room('k', **f)(n, torch.Generator(device=B.DEV).manual_seed(5), True); i = torch.arange(n); said = torch.zeros(n, 3); by = []
        for t in range(64):
            if t % 4 == 0: said = torch.zeros(n, 3)
            w.sense(); a = (said + 1e-3 * torch.rand(n, 3)).argmax(1); good = w.eff(a) == w.best; by.append(good.float().mean().item()); w.step(a); said[i, a] = torch.where(good, 1., -1.)
        res[k] = [sum(by[24 + b::4]) / len(by[24 + b::4]) for b in range(4)]
    want = (1 / 3, 2 / 3, 1, 1); off = max(abs(x - y) for v in res.values() for x, y in zip(v, want)); return off < .03, 'beat by beat after new things come: ' + ' | '.join(f'{k} ' + ' '.join(f'{x:.2f}' for x in v) for k, v in res.items()) + ' (so .75 on the mean is nothing learnt; read the first beat, chance .33)'


def exam():
    torch, B = infant(); p = B.stack([1, 2, 3]); a, b = [B.exam('duo', p, 'AHU', n=12) for _ in range(2)]; return a == b, f'three newborns, rooms A H U: {[q["hidden_fed"] for q in a][0]} twice the same' if a == b else 'the two exams differ'


if __name__ == '__main__' and len(sys.argv) > 1:
    name = sys.argv[1]; ok, say = globals()[name](); print(('PASS ' if ok else 'FAIL ') + f'{name:7s} {say}', flush=True); sys.exit(not ok)
elif __name__ == '__main__':
    t0 = time.time(); env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '-1', 'OMP_NUM_THREADS': '4', 'FIRM': os.environ.get('FIRM', '4.3'), 'GAM': os.environ.get('GAM', '.95'), 'PYTHONWARNINGS': 'ignore', 'PYTHONUTF8': '1'}; ps = {k: subprocess.Popen([sys.executable, __file__, k], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8') for k in PARTS}; bad = 0
    for k, q in ps.items(): out, err = q.communicate(); line = [x for x in out.splitlines() if x[:5] in ('PASS ', 'FAIL ')]; bad += q.returncode != 0; print(line[-1] if line else f'FAIL {k:7s} ' + (err.strip().splitlines() or ['no word'])[-1], flush=True)
    print(f'{len(PARTS) - bad} of {len(PARTS)} pass, {time.time() - t0:.0f} s'); sys.exit(bad > 0)
