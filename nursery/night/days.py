"""gate 11's life (gates/one11.py, untouched) for several arms side by side, a night before every room:   ARMS='asis;empty;night' python night/days.py LIVES SHEET ORDERS PATTERN [blank]     env DAYS BT CELLS WIN MIX"""
import sys, os, time; sys.path[:0] = ['night', 'fast9', '.', 'gates']; n, sheet, orders, pat = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; blank = 'blank' in sys.argv; F = [pat.replace('SEED', str(s)) for s in (4283, 4284, 4285, 4286)]
days, BT = int(os.environ.get('DAYS', 12)), int(os.environ.get('BT', 256)); sys.argv = ['x', str(n), str(sheet), '1901858568', 'R9A8P2', str(days), str(BT), *F]
import torch, one11 as O, night
if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(float(os.environ.get('GB', 5)) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
ar = night.use(O.J); names = os.environ['ARMS'].split(';'); p = O.J.load(F * len(ar)); t0 = time.time(); f = lambda x: ' '.join('%6.3f' % v for v in x.tolist())
def read(wipe):
    Q = [O.life(p, wipe, sheet + q) for q in range(orders)]; kn = Q[0][0]; b = {r: torch.stack([q[1][r] for q in Q]).mean(0) for r in Q[0][1]}; en = torch.stack([q[3] for q in Q]).mean(0); m = lambda rs, a, c: torch.stack([b[r][a:c].mean(0) for r in rs]).mean(0); old, al, nev = range(days // 2), range(days), range(days, len(kn))
    return m(al, 0, 8), m(old, 0, 8), m(nev, 0, 8), m(al, 8, 16), m(nev, 8, 16), en[:days // 2].mean(0), en[days // 2:].mean(0), kn, {k: (m([r for r in al if kn[r] == k], 0, 8), m([r for r in nev if kn[r] == k], 0, 8), torch.stack([en[r] for r in al if kn[r] == k]).mean(0)) for k in 'R9A8P2'}
ba, ol, ne, b2, n2, e1, e2, kn, by = read(False); bl = read(True) if blank else None; print(time.strftime('%F %H:%M'), 'sheets', sheet, 'x', orders, '| lives', n, '| days', days, 'of', BT, '| cells', os.environ.get('CELLS', 4096), 'winners', os.environ.get('WIN', 51), 'mix', os.environ.get('MIX', 1), '|', pat)
for j, nm in enumerate(names):
    s = slice(4 * j, 4 * j + 4); print(f'{nm:24s} back {f(ba[s])} | never {f(ne[s])} | LEAD {f((ba - ne)[s])} mean {float((ba - ne)[s].mean()):.3f} | oldest {f((ol - ne)[s])} | later-first {f((e2 - e1)[s])} | day end {f(e2[s])} | looks 9-16 {f(b2[s])} never {f(n2[s])}' + (f' | blank lead {f((bl[0] - bl[2])[s])}' if blank else ''))
    print('      by kind back/never/day end (mean of four births):', '  '.join(f'{k} {float(by[k][0][s].mean()):.2f}/{float(by[k][1][s].mean()):.2f}/{float(by[k][2][s].mean()):.2f}' for k in 'R9A8P2'), flush=True)
print('seconds', round(time.time() - t0), 'GPU GB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
