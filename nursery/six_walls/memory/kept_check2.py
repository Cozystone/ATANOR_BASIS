"""(seat 기억) kept_check2_.py, and before it, once, what lies in kt/todo.txt (one program and its words a line): so that a small thing thought of later needs no new place in the line."""
import os, sys, runpy, traceback, time; ME = 'WORK/memory_seat/'; mine = list(sys.argv)
while os.path.exists(ME + 'kt/todo.txt'):
    L = [x.split() for x in open(ME + 'kt/todo.txt', encoding='utf-8').read().splitlines() if x.strip()]
    if not L: os.remove(ME + 'kt/todo.txt'); break
    open(ME + 'kt/todo.txt', 'w', encoding='utf-8').write('\n'.join(' '.join(x) for x in L[1:])); sys.argv = L[0]; print('===', *L[0], time.strftime('%H:%M:%S'), flush=True)
    try: runpy.run_path(ME + L[0][0], run_name='__main__')
    except BaseException: traceback.print_exc(file=sys.stdout)
sys.argv = mine; import torch; torch.set_grad_enabled(True); print('=== kept_check2_.py', *mine[1:], os.environ.get('AGAIN'), time.strftime('%H:%M:%S'), flush=True); runpy.run_path(ME + 'kept_check2_.py', run_name='__main__')
