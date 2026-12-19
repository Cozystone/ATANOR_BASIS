"""Paired event propagation microbenchmark. Run with python -B events/cpu.py."""
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median
import numpy as np
import numba
from numba import njit

T, B, N = 32768, 8, 256
DECAY = 0.997
TABLE = DECAY ** np.arange(4097)
WEIGHT = np.linspace(.03, .31, N)


@njit
def encode(flags):
    # Include allocation, scanning and construction of the event list.
    out = np.empty((np.count_nonzero(flags), 3), np.int32)
    k = 0
    for t in range(len(flags)):
        for i in range(N//B):
            if flags[t,i]:
                out[k,0],out[k,1],out[k,2] = t+1,i,flags[t,i]
                k += 1
    return out


@njit(inline='always')
def impulse(h, block, sign, scale):
    for j in range(B):
        i = block*B+j
        h[i] = min(1.,max(-1.,scale*h[i]+sign*WEIGHT[i]))


@njit
def dense(events, end, snapshots):
    h = np.zeros(N)
    k = 0
    for t in range(1,end+1):
        for i in range(N):
            h[i] *= DECAY
        while k<len(events) and events[k,0]==t:
            impulse(h,events[k,1],events[k,2],1.)
            k += 1
        if len(snapshots):
            snapshots[t-1,:] = h
    return h


@njit(inline='always')
def decay(gap):
    return TABLE[gap] if gap<len(TABLE) else DECAY**gap


@njit(inline='always')
def sample(h,last,t,out):
    for b in range(N//B):
        scale = decay(t-last[b])
        for j in range(B):
            out[b*B+j] = scale*h[b*B+j]


@njit
def lazy(events, end, snapshots):
    h = np.zeros(N)
    last = np.zeros(N//B,np.int64)
    next_read = 1
    for k in range(len(events)):
        t,b,sign = events[k,0],events[k,1],events[k,2]
        if t>end:
            break
        if len(snapshots):
            while next_read<t:
                sample(h,last,next_read,snapshots[next_read-1])
                next_read += 1
        impulse(h,b,sign,decay(t-last[b]))
        last[b] = t
    if len(snapshots):
        while next_read<=end:
            sample(h,last,next_read,snapshots[next_read-1])
            next_read += 1
    out = np.empty(N)
    sample(h,last,end,out)
    return out


def timings(calls,seed):
    samples = {key:[] for key in calls}
    for fn,args in calls.values():
        fn(*args)
    for r in range(7):
        for key in list(calls)[::1 if (r+seed)%2 else -1]:
            fn,args = calls[key]
            start = perf_counter_ns()
            fn(*args)
            samples[key].append((perf_counter_ns()-start)/1e6)
    return samples


def trial(p,seed):
    rng = np.random.default_rng(seed)
    flags = ((rng.random((T,N//B))<p)*rng.choice([-1,1],(T,N//B))).astype(np.int8)
    ev = encode(flags)
    empty = np.empty((0,N))
    # Full state at every tick also checks prefix equivalence.
    a,b = np.empty((T,N)),np.empty((T,N))
    dense(ev,T,a)
    lazy(ev,T,b)
    err = float(np.max(np.abs(a-b)))
    for end in (1,39,513,T//2,T):
        err = max(err,float(np.max(np.abs(dense(ev,end,empty)-lazy(ev,end,empty)))))
    assert err<=1.e-5
    calls = dict(dense=(dense,(ev,T,empty)),lazy=(lazy,(ev,T,empty)),
                 encode=(encode,(flags,)), dense_all=(dense,(ev,T,a)),lazy_all=(lazy,(ev,T,b)))
    ms = timings(calls,seed)
    m = {k:median(v) for k,v in ms.items()}
    return dict(seed=seed,p=p,count=len(ev),max_error=err,ms=ms,
                speed=m["dense"]/m["lazy"],full_read_speed=m["dense_all"]/m["lazy_all"],
                including_encode=(m["dense"]+m["encode"])/(m["lazy"]+m["encode"]))


if __name__=="__main__":
    # Exercise long gaps and empty input outside timed trials.
    for ev in (np.empty((0,3),np.int32),np.array([[1,0,1],[5001,0,-1]],np.int32)):
        args=(ev,5002,np.empty((0,N)))
        np.testing.assert_allclose(dense(*args),lazy(*args),atol=1e-12)
    runs=[]
    for p in (.01,.10,1.):
        rows=[trial(p,s) for s in range(101,107)]
        runs.extend(rows)
        print(p,{k:median(r[k] for r in rows) for k in ('speed','full_read_speed','including_encode')},
              max(r['max_error'] for r in rows),flush=True)
    Path(__file__).with_name('cpu.json').write_text(json.dumps(dict(
        cpu='AMD Ryzen 9 9950X3D',numpy=np.__version__,numba=numba.__version__,runs=runs),indent=2))
