"""KEEPD=1,2,4,.. for a joined life (12-30 07:10, seat na): the brains of those parts are kept, no score is printed, only the bellies.   python keepd.py night/live/join_life.py [OUT]      changes the file in place (or writes OUT); does nothing if it is in already"""
import sys; p = sys.argv[1]; s = open(p, encoding='utf-8', newline='').read(); NL = '\r\n' if '\r\n' in s else '\n'; out = sys.argv[2] if len(sys.argv) > 2 else p
def R(a, b):
    global s; assert s.count(a) == 1, (s.count(a), a[:90]); s = s.replace(a, b.replace('\n', NL))
if 'KEEPD' in s: print('it is in already'); sys.exit()
R("EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8));", "EVE = [int(x) for x in os.environ.get('SEE', '1,2,4').split(',') if x], int(os.environ.get('EVE', 8)); KEEPD = [int(x) for x in os.environ.get('KEEPD', '').split(',') if x];"); R("def tell(d, more=''):", "def tell(d, more=''):      # KEEPD=1,2,4 (na, 12-30 07:10, for the strict test): the brains of these parts are kept and no score is printed, only the bellies")
R("    for m in range(M): print(f'   {ARMS[m]:34s} childhood", "    for m in range(0 if KEEPD else M): print(f'   {ARMS[m]:34s} childhood")
R("    if d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d,", "    if KEEPD: print(time.strftime('%m-%d %H:%M'), TAG, 'part', d, f'| belly empty {f(fed / PART)} | {time.time() - t0:.0f} s', flush=True); d in KEEPD and torch.save([{k_: v[m].clone().cpu() for k_, v in E.named(th).items()} for m in range(M)], f'{W}/d{d}.pt')\n    elif d % EVE == 0 or (d - 1) % PER + 1 in SEE: tell(d,")
compile(s, p, 'exec'); open(out, 'w', encoding='utf-8', newline='').write(s); print('written', out)
