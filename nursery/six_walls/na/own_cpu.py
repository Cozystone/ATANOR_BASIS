"""a small stand-in for the engine, so that the counting programs (two_counts, lived_on, exam_own, same_lives) also run on the processor (12-30 08:30, seat na).   import own_cpu before two_counts ; on the card it does nothing"""
import os, gift, torch, plain_5 as J, anyroom as Y
if not hasattr(Y, 'E'):
    base = J.load([os.environ.get('BASE_BRAIN', 'out/snap/one5_yIL892ADGHKNPRJm_4286_u300.pt')])
    class E:
        OFF = {}; n_ = 0
        for k_, v_ in base.items(): OFF[k_] = (n_, n_ + v_[0].numel(), tuple(v_.shape[1:])); n_ += v_[0].numel()
        flat = staticmethod(lambda d: torch.cat([d[k].float().reshape(len(d[k]), -1) for k in base], 1).clone())
        load = staticmethod(lambda files: E.flat(J.load(files)))
        named = staticmethod(lambda th: {k: th[:, a:b].reshape(len(th), *s) for k, (a, b, s) in E.OFF.items()})
        lists = staticmethod(lambda z: E.flat({k: torch.stack([(d[k].float().reshape(v.shape[1:]) if k in d else v[0]) for d in z]) for k, v in base.items()}))
    Y.E = E; missing = lambda z: [k for k in base if k not in z[0]]
    def mend(T2): T2.flat = E.lists      # what a run's own copies do not name (nothing learnt there) is taken from birth
else: mend = lambda T2: None
