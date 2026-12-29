"""`import gift` before plain_5 / engine / anyroom puts the files of food_gift in their place for that program only (they read everything else from fast9).  For trying the gift before the four files are copied over."""
import os, sys, types; from pathlib import Path
G = Path(__file__).resolve().parent / (os.environ.get('GIFTDIR') or ('wide_gift' if os.environ.get('SHEETS') else 'food_gift')); F9 = Path(__file__).resolve().parent.parent / 'nursery' / 'fast9'      # SHEETS=32 64 128: a memory of more sheets, newborn ones beside the grown (give_sheets.py)
class _Find:
    def find_spec(s, name, path=None, target=None):
        if name in ('plain_5', 'engine', 'anyroom'): from importlib.util import spec_from_loader; return spec_from_loader(name, s)
    def create_module(s, spec): return None
    def exec_module(s, m):
        t = open(G / (m.__name__ + '.py'), encoding='utf-8').read(); m.__file__ = str(F9 / (m.__name__ + '.py')); t = t.replace("(HERE / 'bank.cu').read_text()", f"Path(r'{G / 'bank.cu'}').read_text()"); t = t.replace("(HERE / 'joint.cu').read_text()", f"Path(r'{G / 'joint.cu'}').read_text()") if (G / 'joint.cu').exists() else t
        t = t.replace("(HERE / 'lead.cu').read_text()", f"Path(r'{G / 'lead.cu'}').read_text()") if (G / 'lead.cu').exists() and __import__('os').environ.get('DOUBT', '1') == '1' else t      # 12-30 08:35 (na): only a folder that has one of its own (pair_doubt)
        if m.__name__ == 'anyroom':
            import os
            if os.environ.get('CPU'): t = t.replace('import torch, engine as E, plain_5 as J', 'import torch, plain_5 as J').split("if __name__ ==")[0]
        exec(compile(t, m.__file__, 'exec'), m.__dict__)
assert not any(x in sys.modules for x in ('plain_5', 'engine', 'anyroom')), 'import gift first'
sys.meta_path.insert(0, _Find()); OP = 1901858568 - (1 << 31)
