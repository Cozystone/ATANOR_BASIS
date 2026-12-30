"""A .pt read without torch (numpy only, so it need not stand at the door).  load(path) -> the same thing with arrays in place of tensors."""
import zipfile, pickle, numpy as np
KIND = {'FloatStorage': 'f4', 'DoubleStorage': 'f8', 'HalfStorage': 'f2', 'LongStorage': 'i8', 'IntStorage': 'i4', 'ShortStorage': 'i2', 'CharStorage': 'i1', 'ByteStorage': 'u1', 'BoolStorage': '?'}
def load(path):
    z = zipfile.ZipFile(path); top = [n for n in z.namelist() if n.endswith('data.pkl')][0]; root = top[:-len('data.pkl')]
    def rebuild(st, off, size, stride, *_): a = np.lib.stride_tricks.as_strided(st[off:], shape=size, strides=[s * st.itemsize for s in stride]) if len(size) else st[off]; return np.array(a)
    class U(pickle.Unpickler):
        def find_class(s, m, n):
            if m == 'torch._utils' and n in ('_rebuild_tensor_v2', '_rebuild_tensor'): return rebuild
            if m == 'torch' and n in KIND: return n
            if m == 'collections' and n == 'OrderedDict': return dict
            if m.startswith('numpy') or m == '_codecs': return super().find_class(m, n)
            raise pickle.UnpicklingError(f'{m}.{n} is not allowed')
        def persistent_load(s, pid): _, kind, key, _, _ = pid; return np.frombuffer(z.read(root + 'data/' + key), KIND[kind])
    return U(z.open(top)).load()
