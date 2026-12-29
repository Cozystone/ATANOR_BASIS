# fast9/anyroom.py's lives with the brain of foodmind.py (and the engine of enginef.py when the card is there); on the processor without the card's engine (seat na)
import os, foodmind
FT_ = []; _s = open('fast9/anyroom.py', encoding='utf-8').read().split("if __name__ ==")[0]
def _r(a, b):
    global _s; assert _s.count(a) == 1, (a[:70], _s.count(a)); _s = _s.replace(a, b)
_r('import torch, engine as E, plain_5 as J', 'import torch, foodmind; J = foodmind.J\nif not os.environ.get("CPU"): import enginef; E = enginef.E\nimport torch')
_r("if rec: X = torch.cat([look.flatten(1)", "if rec: FT_.append(st[5][..., J.GB:2 * J.GB].float()); X = torch.cat([look.flatten(1)")
exec(compile(_s, 'fast9/anyroom.py', 'exec'), globals())
