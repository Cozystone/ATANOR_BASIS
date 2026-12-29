"""seat maker, 12-30 05:35: a workbench that goes through the door once and stays: takes one job after another (files in bench/NAME_in/*.py, oldest first), runs each in this same process, writes what it says to the file beside it (.txt), moves on.  Goes away by itself after IDLE minutes without a job, or when bench/NAME_in/stop is there.
python bench.py NAME [cpu|gpu]"""
import sys, os, time, types, traceback, glob, io, contextlib, gc
NAME, WHERE = sys.argv[1], (sys.argv[2:] + ['cpu'])[0]; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; BOX = HERE + NAME + '_in/'; os.makedirs(BOX, exist_ok=True); IDLE = 15
if WHERE == 'cpu': os.environ['CPU'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; rt = types.ModuleType('rt'); rt.__file__ = 'rt.py'; none = lambda *a, **k: None; [setattr(rt, x, none) for x in ('build', 'run', 'launch', 'call', 'go')]; sys.modules['rt'] = rt
os.chdir(HERE + '../../nursery'); sys.path[:0] = ['fast9', '.', 'gates', 'body', 'night/live', HERE + '../hand']; sys.argv = ['x', '-']
import torch, numpy as np; torch.set_num_threads(3); torch.set_grad_enabled(False)
if WHERE == 'cpu': import plain_5 as J, infant2 as I, roomsS, roomM, roomsQ, roomW, room8n, roomR, roomN, roomL, roomT, roomF, roomO
else: import anyroom as Y; torch.cuda.set_per_process_memory_fraction(3 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
class Out(io.TextIOBase):      # everything a job says goes to its own file at once
    def __init__(s, f): s.f = open(f, 'a', encoding='utf-8', buffering=1)
    def write(s, x): s.f.write(x); s.f.flush(); return len(x)
    def flush(s): s.f.flush()
print(time.strftime('%T'), 'bench', NAME, WHERE, 'open', flush=True); last = time.time()
while time.time() - last < IDLE * 60 and not os.path.exists(BOX + 'stop'):
    jobs = sorted(glob.glob(BOX + '*.py'), key=os.path.getmtime)
    if not jobs: time.sleep(1); continue
    f = jobs[0].replace('\\', '/'); src = open(f, encoding='utf-8').read(); done = f[:-3] + '.done'; os.replace(f, done); o = Out(f[:-3] + '.txt'); t = time.time(); print(time.strftime('%T'), 'job', os.path.basename(f), flush=True); torch.set_grad_enabled(False)
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(o):
        print(time.strftime('%F %T'), 'begins', flush=True)
        try: exec(compile(src, done, 'exec'), {'__name__': '__job__', '__file__': done})
        except BaseException: traceback.print_exc()
        print(time.strftime('%F %T'), f'ends after {time.time() - t:.0f} s', flush=True)
    for x in gc.get_objects():      # the drawers of pictures of this job are shut before the next one opens its own: of two in one program one goes blind, sooner or later (06:37: d1_flock saw nothing from its seventh visit on)
        if type(x).__name__ == 'Renderer':
            try: x.close()
            except BaseException: pass
    gc.collect(); last = time.time()
print(time.strftime('%T'), 'bench', NAME, 'closed', flush=True)
