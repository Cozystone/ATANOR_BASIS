import ctypes
class M(ctypes.Structure): _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'ae')]
m = M(); m.dwLength = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); print('committed', round((m.tpf - m.apf) / 2 ** 30, 1), 'of', round(m.tpf / 2 ** 30, 1), '| physical free', round(m.ap / 2 ** 30, 1))
