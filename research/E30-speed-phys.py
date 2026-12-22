"""Physics of many lives in one call: the very same mj_step on the very same MjData, called from numba threads (no Python lock).
Per life: ctrl in, BEAT frames of FRAME steps, largest touch over the frames, qpos out - exactly World._run without skin."""
import ctypes, os, sys
from pathlib import Path
import numpy as np, mujoco
_old = sys.modules.get('coverage'); sys.modules['coverage'] = None       # gen1 has its own coverage.py, which numba would take for the coverage package
import numba
from numba import njit, prange
if _old is None: del sys.modules['coverage']
else: sys.modules['coverage'] = _old
_dll = ctypes.CDLL(str(Path(mujoco.__file__).parent / 'mujoco.dll'))
_step = _dll.mj_step; _step.argtypes = [ctypes.c_int64, ctypes.c_int64]; _step.restype = None       # addresses passed as whole numbers
_cpy = ctypes.CDLL('msvcrt').memcpy; _cpy.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]; _cpy.restype = None
@njit(parallel=True, nogil=True)
def _run(m, idx, D, C, Q, S, ctrl, q, touch, frames, steps):
    for j in prange(len(idx)):
        i = idx[j]; tm = np.zeros(4); sd = np.empty(4)
        _cpy(C[i], ctrl.ctypes.data + i * 48, 48)
        for _ in range(frames):
            for _ in range(steps): _step(m, D[i])
            _cpy(sd.ctypes.data, S[i], 32)
            for k in range(4):
                if sd[k] > tm[k] or sd[k] != sd[k]: tm[k] = sd[k]
        _cpy(q.ctypes.data + i * 64, Q[i], 64)
        for k in range(4): touch[i, k] = tm[k]
class Physics:
    """d: list of MjData that share (bitwise equal) model m."""
    def __init__(s, m, d, threads=16):
        s.m, s.d, s.threads = m, d, threads; assert m.nq == 8 and m.nu == 6 and m.nsensordata == 4
        ad = lambda f: np.array([f(x).ctypes.data for x in d], np.int64)
        s.D = np.array([x._address for x in d], np.int64); s.C = ad(lambda x: x.ctrl); s.Q = ad(lambda x: x.qpos); s.S = ad(lambda x: x.sensordata)
    def run(s, idx, ctrl, q, touch, frames, steps):
        numba.set_num_threads(min(s.threads, numba.get_num_threads() if s.threads > numba.config.NUMBA_NUM_THREADS else s.threads))
        assert ctrl.flags.c_contiguous and q.flags.c_contiguous and q.dtype == np.float64 and ctrl.dtype == np.float64
        if len(idx): _run(s.m._address, idx, s.D, s.C, s.Q, s.S, ctrl, q, touch, frames, steps)
