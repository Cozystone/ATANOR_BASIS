"""Lives x beats per second, old against new, with memory.   python bench.py old 128,512 | new 1x128,4x128,5x512 [split] [threads] [graph 0/1] | rear old|new K"""
import boot, os, sys, time, ctypes, subprocess
if __name__ == '__main__' and sys.argv[1] == 'new':
    for k, v in zip(('SPEED_SPLIT', 'SPEED_THREADS', 'SPEED_GRAPH'), sys.argv[3:]): os.environ[k] = v
import numpy as np, torch
import grow41 as G, fast as Fa
from world32 import Rooms
class MS(ctypes.Structure): _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ('total', 'free', 'tpf', 'apf', 'tv', 'av', 'ae')]
def ram():
    m = MS(); m.l = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free / 2 ** 30, m.apf / 2 ** 30
def rss():
    import psutil; i = psutil.Process().memory_info(); return i.rss / 2 ** 30, getattr(i, 'peak_wset', 0) / 2 ** 30, i.private / 2 ** 30
def sync():
    if Fa.CUDA: torch.cuda.synchronize()
def others():
    try: return subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,power.draw', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip() + ' | rear43 running: ' + str(sum('rear43' in ' '.join(p.info['cmdline'] or []) for p in __import__('psutil').process_iter(['cmdline'])))
    except Exception as e: return str(e)
def mem():
    r = rss(); f = ram(); g = (torch.cuda.max_memory_allocated() / 2 ** 30, torch.cuda.max_memory_reserved() / 2 ** 30) if Fa.CUDA else (0, 0)
    return f'process RAM {r[0]:.1f} peak {r[1]:.1f} commit {r[2]:.1f} GB, free RAM {f[0]:.1f} commit free {f[1]:.1f}; card peak {g[0]:.2f} alloc {g[1]:.2f} reserved GB'
@torch.no_grad()
def main():
    m = sys.argv[1]; T = int(os.environ.get('BENCH_T', '192')); print('before:', others(), flush=True)
    if m == 'rear':
        import rear43 as R; K = int(sys.argv[3]); st = [R.load(i % 5) for i in range(K)]; nets = [v[0].eval() for v in st]; g = [v[3] for v in st]; th = [v[4] for v in st]
        for rep in range(3):
            sync(); t0 = time.perf_counter(); ws = [(Rooms(128, 59900000 + 10 * rep + i) if sys.argv[2] == 'old' else Fa.small(Rooms, 128, 59900000 + 10 * rep + i)) for i in range(K)]; t1 = time.perf_counter()
            bs = [R.lived(a, b, c, w) for a, b, c, w in zip(nets, g, th, ws)] if sys.argv[2] == 'old' else Fa.lived_many(nets, g, th, ws); sync(); t2 = time.perf_counter()
            with torch.enable_grad(): [R.step36(n.train(), v[1], b, 1) for n, v, b in zip(nets, st, bs)]
            sync(); t3 = time.perf_counter(); [w.pool.shutdown() for w in ws]; print(f'rear {sys.argv[2]} {K} x 128 x 384: worlds {t1-t0:.2f} s, living {t2-t1:.2f} s = {K*128*384/(t2-t1):.0f} life-beats/s, gradient {t3-t2:.2f} s | {mem()}', flush=True)
        return
    for spec in sys.argv[2].split(','):
        K, n = (1, int(spec)) if m == 'old' else (int(v) for v in spec.split('x')); c0 = [G.model(f'X{j % 5}') for j in range(min(K, 5))]; th = [Fa.theta(f'X{j % 5}', 'grown') for j in range(5)]
        if ram()[0] < 12: print('stop: free RAM', ram()); return
        for rep in range(2):
            t0 = time.perf_counter(); ws = [Fa.small(G.room, n, 58900000 + j + 100 * rep, 'color') for j in range(K)]; cs = [G.being(c0[j % 5], n, th[j % 5]) for j in range(K)]
            if ram()[0] < 12: print('stop: free RAM', ram()); return
            sync(); t1 = time.perf_counter(); wt = [0., 0., 0.]
            if m == 'new':
                E = Fa.Engine
                for q, nm in enumerate(('_think', '_wait', '_move')):
                    base = getattr(E, nm[1:]) if not hasattr(E, nm) else getattr(E, nm); setattr(E, nm, base)
                    def f(s, *a, q=q, base=base):
                        t = time.perf_counter(); r = base(s, *a); wt[q] += time.perf_counter() - t; return r
                    setattr(E, nm[1:], f)
                Fa.live_many(cs, ws, T)
            else: G.live(cs[0], ws[0], T)
            sync(); t2 = time.perf_counter(); al = float(torch.cat([w.alive for w in ws]).float().mean()); [w.pool.shutdown() for w in ws]
        nb = K * n * T; print(f'{m} {spec} {sys.argv[3:]}: {nb/(t2-t1):.0f} life-beats/s, {1e3*(t2-t1)/T:.2f} ms a beat (send {1e3*wt[0]/T:.2f}, wait for the card {1e3*wt[1]/T:.2f}, body {1e3*wt[2]/T:.2f}); worlds built in {t1-t0:.2f} s; alive at end {al:.2f} | {mem()}', flush=True)
        if m == 'new': print('   physics scratch: warnings, largest use', Fa.overflow(ws[0]), flush=True)
        del ws, cs
    print('after:', others(), flush=True)
if __name__ == '__main__': main()
