"""Own kernels on the card: CUDA C++ source, compiled while running by the nvrtc library that comes with torch, launched on torch tensors in torch's own context and stream.
Nothing to download, no compiler to install.
   K = rt.build(source)            all functions marked  extern "C" __global__  in source
   K.name(n, a, b, 3, 2.5, block=64)   n threads, one a life (or whatever the kernel means by a thread); tensors go as pointers, whole numbers as int, others as float"""
import ctypes as C, hashlib, os, time
from pathlib import Path
import torch
torch.zeros(1, device='cuda'); LIB = Path(torch.__file__).parent / 'lib'; os.add_dll_directory(str(LIB)); rtc, cu = C.CDLL(str(LIB / 'nvrtc64_120_0.dll')), C.WinDLL('nvcuda.dll'); CACHE = Path(__file__).parent / 'cache'; CACHE.mkdir(exist_ok=True)
ARCH = 'sm_%d%d' % (torch.cuda.get_device_properties(0).major, torch.cuda.get_device_properties(0).minor)
def _ok(r, what):
    if r: raise RuntimeError(f'{what}: error {r}')
def compile_(src, opts=()):
    o = [f'--gpu-architecture={ARCH}', '--std=c++17', '-ftz=true', '-prec-div=false', '-prec-sqrt=false', '-fmad=true', *opts]; key = CACHE / (hashlib.sha256((src + '\n'.join(o)).encode()).hexdigest()[:24] + '.cubin')
    if key.exists(): return key.read_bytes()
    p = C.c_void_p(); _ok(rtc.nvrtcCreateProgram(C.byref(p), src.encode(), b'k.cu', 0, None, None), 'create'); arr = (C.c_char_p * len(o))(*[x.encode() for x in o]); r = rtc.nvrtcCompileProgram(p, len(o), arr); n = C.c_size_t(); rtc.nvrtcGetProgramLogSize(p, C.byref(n)); log = C.create_string_buffer(n.value); rtc.nvrtcGetProgramLog(p, log)
    if r: raise RuntimeError(log.value.decode(errors='replace')[:6000])
    rtc.nvrtcGetCUBINSize(p, C.byref(n)); b = C.create_string_buffer(n.value); _ok(rtc.nvrtcGetCUBIN(p, b), 'cubin'); rtc.nvrtcDestroyProgram(C.byref(p)); tmp = key.with_suffix(f'.{os.getpid()}'); tmp.write_bytes(b.raw); os.replace(tmp, key); return b.raw
class build:
    def __init__(s, src, opts=()): s._m = C.c_void_p(); s._bin = compile_(src, opts); _ok(cu.cuModuleLoadData(C.byref(s._m), s._bin), 'load'); s._f = {}
    def __getattr__(s, name):
        if name.startswith('_'): raise AttributeError(name)
        f = C.c_void_p(); _ok(cu.cuModuleGetFunction(C.byref(f), s._m, name.encode()), 'no kernel ' + name); s._f[name] = f
        def go(n, *args, block=64):
            v = [C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else C.c_int(a) if isinstance(a, (int, bool)) else C.c_float(a) for a in args]; pp = (C.c_void_p * len(v))(*[C.cast(C.pointer(x), C.c_void_p) for x in v])
            _ok(cu.cuLaunchKernel(f, (n + block - 1) // block, 1, 1, block, 1, 1, 0, None, pp, None), 'launch ' + name)
        setattr(s, name, go); return go
    def _size(s, name):      # threads a block may have, shared bytes, private bytes a thread, registers
        getattr(s, name); q = C.c_int(); out = {}
        for k, a in dict(threads=0, shared=1, private=3, registers=4).items(): cu.cuFuncGetAttribute(C.byref(q), a, s._f[name]); out[k] = q.value
        return out
if __name__ == '__main__':
    k = build('extern "C" __global__ void twice(float*x,int n,float c){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]=x[i]*c+i;}'); x = torch.ones(1000, device='cuda'); k.twice(1000, x, 1000, 2.); print(ARCH, x[:4].tolist(), x[-1].item()); torch.cuda.synchronize(); t = time.time()
    for _ in range(10000): k.twice(1000, x, 1000, 1.)
    a = time.time() - t; torch.cuda.synchronize(); print(f'one launch: {a / 1e4 * 1e6:.1f} us to start, {(time.time() - t) / 1e4 * 1e6:.1f} us done')
