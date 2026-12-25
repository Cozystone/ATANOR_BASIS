"""faults.py: are the checks sharp enough?  One fault at a time is planted in a copy of lands.py (in memory only) and checks.py is run on it. Every fault should be caught; the untouched rooms should pass.     python faults.py LIVES [WORDS: only the faults whose name holds one of these]"""
import os, sys, io, types, runpy, contextlib
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'; sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); SRC = (HERE / 'lands.py').read_text(encoding='utf-8'); n, ONLY = sys.argv[1], sys.argv[2:]
FAULTS = [('nothing changed', '', ''),
    ('lamp and bell turn with chance .16', ', FLIP = .15, .075, .05, .15', ', FLIP = .15, .075, .05, .16'),
    ('the shift is always 1', '1 + s.ri(2, n), torch', '1 + 0 * s.ri(2, n), torch'),
    ('taste does not turn with the sign', 'torch.where(s.c == 0, z.argmax(1), z.argmin(1))', 'z.argmax(1)'),
    ('thing and place changed over', 's.follows == 0, thing, torch.where(s.follows == 1', 's.follows == 1, thing, torch.where(s.follows == 0'),
    ('lamp and bell changed over', 's.sign == 1, s.lampnow, torch.where(s.sign == 2', 's.sign == 2, s.lampnow, torch.where(s.sign == 1'),
    ('the shift is taken off, not added', 's.g_ + s.c * s.s_', 's.g_ - s.c * s.s_'),
    ('crossed hands are never straight', 'ENDS[ri(24)]', 'ENDS[1 + ri(23)]'),
    ('gain bounded before hunger is taken', 'x = s.store + dv - SINK', 'x = (s.store + dv).clamp(max=1) - SINK'),
    ('the loss is .08', 'GOOD, BAD, SINK, FLIP = .15, .075', 'GOOD, BAD, SINK, FLIP = .15, .08'),
    ('harm weighs on the gain too', 'torch.where(right, GOOD,', 'torch.where(right, GOOD * torch.as_tensor(s.harm, device=DEV),'),
    ('the good number stays through the doors', 's.g_ = torch.where(d, g_, s.g_)', 's.g_ = torch.where(d & (t == 0), g_, s.g_)'),
    ('only two of the three looks are new', "s.base = torch.where(d[:, None, None], base, s.base)", "s.base = torch.where(d[:, None, None] & ((torch.arange(K) < 2) | (t == 0))[None, :, None], base, s.base)"),
    ('lamp is tossed anew at a door', 's.lampnow = s.lampnow ^ (s.r(n) < FLIP)', 's.lampnow = s.lampnow ^ (s.r(n) < torch.where(d, .5, FLIP))'),
    ('rooms of 5 to 10 seconds', '5 + s.ri(7, n)', '5 + s.ri(6, n)'),
    ('exam doors every 9 seconds', 'torch.full((n,), 8, device=DEV)', 'torch.full((n,), 9, device=DEV)'),
    ('only three orders of the things', 'STAND[s.ri(6, n)]', 'STAND[2 * s.ri(3, n)]'),
    ('no sound while the bell is off', 's.sound = s.tones[s.i, s.bellnow.long()]', 's.sound = s.tones[s.i, s.bellnow.long()] * s.bellnow[:, None]'),
    ('belly held at .2 in every childhood too', 'torch.ones_like(coin) if s.hid else coin', 'torch.ones_like(coin)'),
    ('lawless land keeps the order of the ends', 'torch.where(who[:, None], wire, s.wire)', 'torch.where(who[:, None] & ((s.t == 0) | (q % 2 != s.q % 2))[:, None], wire, s.wire)'),
    ('rounding decides about death', 'HAIR = 1e-6', 'HAIR = 0.'),
    ('a never lived kind slips into childhood', 'tuple(q for q in range(18) if q not in NEVER)', 'tuple(q for q in range(18) if q not in NEVER[1:])')]
missed = 0; FAULTS = [f for f in FAULTS if not ONLY or not f[1] or any(w in f[0] for w in ONLY)]
for what, a, b in FAULTS:
    assert not a or SRC.count(a) == 1, (what, SRC.count(a)); m = types.ModuleType('lands'); m.__file__ = str(HERE / 'lands.py'); sys.modules['lands'] = m
    if 'infant2' in sys.modules: sys.modules['infant2'].WORLDS.pop('lands', None)
    exec(compile(SRC.replace(a, b) if a else SRC, 'lands (with a fault)', 'exec'), m.__dict__); out = io.StringIO(); sys.argv = ['checks.py', n]; end = ''
    try:
        with contextlib.redirect_stdout(out): runpy.run_path(str(HERE / 'checks.py'), run_name='__main__')
    except Exception as e: end = f'stopped with {type(e).__name__}: {str(e)[:80]}'
    said = [l for l in out.getvalue().splitlines() if l.startswith('FAILURES')]; found = end or (said[0] if said else '?'); ok = ('none' in found) == (not a); missed += not ok
    print(f'{"ok    " if ok else "MISSED"} {what:44s} -> {found[:230]}', flush=True)
print('planted', len(FAULTS) - 1, '| not as it should be:', missed)
