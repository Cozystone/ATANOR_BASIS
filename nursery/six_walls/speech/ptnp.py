"""Reads a torch file with numpy alone (12-30, speech): no torch, 70 MB instead of a gigabyte and a half.  Only plain tensors, dicts, lists; anything else is refused."""
import zipfile, pickle, io, numpy as np
DT = dict(FloatStorage=np.float32, DoubleStorage=np.float64, HalfStorage=np.float16, LongStorage=np.int64, IntStorage=np.int32, ShortStorage=np.int16, BoolStorage=np.bool_, ByteStorage=np.uint8, CharStorage=np.int8)
def load(f):
    z = zipfile.ZipFile(f); pk = next(x for x in z.namelist() if x.endswith('data.pkl')); pre = pk[:-8]; seen = {}
    def rebuild(sto, off, size, stride, *a): return np.lib.stride_tricks.as_strided(sto[off:], size, [x * sto.itemsize for x in stride]).copy() if len(size) else sto[off].copy()
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if (mod, name) == ('torch._utils', '_rebuild_tensor_v2'): return rebuild
            if (mod, name) == ('collections', 'OrderedDict'): return dict
            if mod == 'torch' and name in DT: return name
            if (mod, name) == ('torch', 'device'): return str
            raise pickle.UnpicklingError(f'refused: {mod}.{name}')
        def persistent_load(s, pid):
            _, typ, key, _, _ = pid
            if key not in seen: seen[key] = np.frombuffer(z.read(pre + 'data/' + key), DT[typ])
            return seen[key]
    return U(io.BytesIO(z.read(pk))).load()
