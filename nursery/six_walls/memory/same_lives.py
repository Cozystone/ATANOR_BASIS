"""same_lives.py   (seat 기억, 12-30 11:22)   Copies side by side in one room, every copy asked the SAME lives, those that one alone would get: while `with same(M, n):` holds, a draw of M*n rows is a draw of n rows laid M times under one another."""
import torch, contextlib
@contextlib.contextmanager
def same(M, n):
    if M == 1: yield; return
    old = {k: getattr(torch, k) for k in ('rand', 'randn', 'randint', 'randperm')}; Q = M * n; lay = lambda x: x.repeat(M, *[1] * (x.dim() - 1))
    def shaped(f, skip):      # rand(3, 4, ..) or rand((3, 4), ..) ; randint(low, high, size) or randint(high, size)
        def g(*a, **k):
            if skip:
                at = [i for i, x in enumerate(a) if isinstance(x, (tuple, list, torch.Size))]
                if at and len(a[at[0]]) and a[at[0]][0] == Q: a = list(a); a[at[0]] = (n, *a[at[0]][1:]); return lay(f(*a, **k))
                if 'size' in k and len(k['size']) and k['size'][0] == Q: k = {**k, 'size': (n, *k['size'][1:])}; return lay(f(*a, **k))
                return f(*a, **k)
            s = a[0] if a and isinstance(a[0], (tuple, list, torch.Size)) else a; return lay(f((n, *s[1:]), **k)) if len(s) and s[0] == Q else f(*a, **k)
        return g
    perm = lambda x, **k: (old['randperm'](n, **k)[None] + torch.arange(M, device=k.get('device'))[:, None] * n).flatten() if x == Q else old['randperm'](x, **k)
    torch.rand, torch.randn, torch.randint, torch.randperm = shaped(old['rand'], 0), shaped(old['randn'], 0), shaped(old['randint'], 1), perm
    try: yield
    finally: [setattr(torch, k, v) for k, v in old.items()]
