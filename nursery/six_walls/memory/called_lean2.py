"""(seat 기억) Some small programs in one process, so that they take one place in the line: called_lean2_.py (its docstring says what), turned_check.py, called_lean3.py, and how often an old name must be said again in the dreams (kept_check2.py, AGAIN of 32)."""
import os, sys, runpy, traceback, time; ME = 'WORK/memory_seat/'
for f, a, env in (('called_lean2_.py', sys.argv[1:], {}), ('turned_check.py', [], {}), ('called_lean3.py', ['32'], {}), *[('kept_check2.py', ['8'], dict(LR='3e-4', AGAIN=str(n))) for n in (3, 1, 8)]):
    sys.argv = [f, *a]; os.environ.update(env); print('===', f, env, time.strftime('%H:%M:%S'), flush=True)
    try: runpy.run_path(ME + f, run_name='__main__')
    except BaseException: traceback.print_exc(file=sys.stdout)
