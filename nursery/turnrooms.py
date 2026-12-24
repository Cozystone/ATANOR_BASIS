"""Rooms whose rule keeps turning, or hangs on what was just eaten: where a rule for coming back could do harm (12-24 20:55).   python turnrooms.py WIRE    env ORG"""
import os, sys, time; wire = sys.argv[1]; sys.argv = ['x', wire, 'none']; t0 = time.time(); import torch; O = __import__(os.environ.get('ORG', 'organ35')); import laws as Lw, infant2 as I; from infant2 import DEV
CH = dict(place_once=dict(when=Lw.NONE, att=Lw.PLACE, turn=1, cross=0), lamp_look_often=dict(when=Lw.LAMP, att=Lw.LOOK, turn=2, cross=0), look_often=dict(when=Lw.NONE, att=Lw.LOOK, turn=2, cross=0), sound_look_often=dict(when=Lw.SOUND, att=Lw.LOOK, turn=2, cross=0), after_look=Lw.NEW['after_look'], after_place=Lw.NEW['after_place']); out = []; fired = []
if hasattr(O.Memory, 'ask') and 'WAKE' in vars(O):
    a0 = O.Memory.ask
    def ask(s, u, t=None): r = a0(s, u, t); t is not None and fired.append(s.back.float().mean().item()); return r
    O.Memory.ask = ask
for k, f in CH.items(): fired.clear(); ok = O.walk(Lw.room('k', **f)(O.n, torch.Generator(DEV).manual_seed(5), True), 256, O.WIRE)[0]; out.append(f'{k} {ok[24:64].mean():.2f}/{ok[192:].mean():.2f}' + (f' ({sum(fired) * 100 / len(fired):.0f}% fired)' if fired else ''))
print(' '.join(f'{k}={v}' for k, v in os.environ.items() if k in ('ORG', 'WAKE', 'REST', 'TR', 'SPLIT', 'FADE', 'NOV', 'N', 'REV', 'POOL', 'PGJ', 'C', 'SPAN', 'UNIT', 'PAGE', 'ALPHA', 'NOISE')), 'wire', wire, '|', ' | '.join(out), f'| {time.time() - t0:.0f} s', flush=True)
