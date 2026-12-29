"""seat maker, 12-30: one safe copy of the home child's saved life.  The home replaces parent/life.pt once a minute from the very thread in which the child lives; a reader that holds the file at that moment would make the replace fail and end the life.
So: the time of the last save is read from the folder's list (the file is not opened), the copy is taken 4 to 30 seconds after a save, in one read, and the file is opened so that others may still replace it."""
import os, sys, time, _winapi, msvcrt
SRC, OUT = sys.argv[1], sys.argv[2]
def saved(): return next(e.stat().st_mtime for e in os.scandir(os.path.dirname(SRC)) if e.name == os.path.basename(SRC))
for _ in range(150):
    age = time.time() - saved()
    if 4 < age < 30: break
    time.sleep(1)
else: sys.exit('no quiet moment found; nothing was opened')
t = time.perf_counter(); h = _winapi.CreateFile(SRC, 0x80000000, 1 | 2 | 4, 0, 3, 0x80, 0); fd = msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY); b = os.read(fd, 1 << 24); os.close(fd); took = time.perf_counter() - t
assert len(b) == 16959 or len(b) > 1000; open(OUT, 'xb').write(b); print('age of the save %.0f s, held open %.2f ms, bytes %d' % (age, took * 1000, len(b)))
