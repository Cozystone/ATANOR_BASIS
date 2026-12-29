"""go.py PROGRAM OUTNAME BIRTHS "args" ... : runs PROGRAM HOURS SEED WHO keys over births, at most 10 at once, writes out/OUTNAME.txt (new file each time, never overwritten), prints the means.
   BIRTHS like 2001-2016.  args : 'HOURS WHO key=value ...' """
import sys, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

def births(s):
    a, b = s.split('-') if '-' in s else (s, s); a, b = int(a), int(b); assert 2001 <= a <= b <= 2048; return list(range(a, b + 1))

def run(prog, args, seeds, name, pool=10, limit=600):
    f = os.path.join(OUT, name + '.txt'); k = 1
    while os.path.exists(f): k += 1; f = os.path.join(OUT, '%s__%d.txt' % (name, k))
    hours, who, *keys = args.split()
    def one(s): return subprocess.run([os.path.join(HERE, prog + '.exe'), hours, str(s), who, *keys], capture_output=True, text=True, timeout=limit).stdout
    with ThreadPoolExecutor(pool) as ex: L = list(ex.map(one, seeds))
    with open(f, 'w', newline='\n') as g: g.write('# %s %s | %s\n' % (prog, args, time.strftime('%H:%M:%S'))); g.writelines(L)
    return parse(L), os.path.basename(f)

def parse(L):
    R = {}
    for l in L:
        p = l.split()
        if not p or p[0] == '#': continue
        d = {}
        for a, b in zip(p[1::2], p[2::2]):
            try: d[a] = float(b)
            except ValueError: pass
        R[int(p[0])] = d
    return R

def load(name): return parse(open(os.path.join(OUT, name + '.txt')).readlines())

def mean(R, k):
    v = [d[k] for d in R.values() if k in d]; return sum(v) / len(v) if v else float('nan')

def show(R, title, keys=None):
    ks = keys or list(next(iter(R.values())))
    out = []
    for k in ks:
        v = [d[k] for d in R.values() if k in d]
        if v: out.append('%s %.4g (%.4g..%.4g)' % (k, sum(v) / len(v), min(v), max(v)))
    print('%-34s %2d | %s' % (title, len(R), ' '.join(out))); sys.stdout.flush()

if __name__ == '__main__':
    prog, name, bb, args = sys.argv[1:5]; R, f = run(prog, args, births(bb), name); show(R, f)
