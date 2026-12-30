"""npz_home.py (ga, 12-30 09:14): the mended home (ear_break13_0850.py) for a brain whose links have changed in the hand's night (own_act7, OUT=file.npz).   LINKS=file.npz#CHILD BRAIN=birth WAYS=..   python npz_home.py LIVES LOOKS SEED
   beside her wholeness: how often she is there at the very next look when told by lamp and name (with the sheet ; `bare`: the sheet empty, so her brain's own ear alone) and at the FIRST telling of her life"""
import os, sys; S = 'WORK/'; sys.path.insert(0, S + 'mouth'); import numpy as np, ptnp; old_ = ptnp.load
class Npz:
    def __init__(s, f): s.z = np.load(f)
    def __getitem__(s, c): return {k.split('|', 1)[1]: s.z[k] for k in s.z.files if k.startswith(f'{c}|')}
ptnp.load = lambda f, *a, **k: Npz(f) if str(f).endswith('.npz') else old_(f, *a, **k)
txt = open(S + 'ga_wall3/ear_break13_0850.py', encoding='utf-8').read(); cut = "compile(src, 'ear_break', 'exec'); exec("; assert txt.count(cut) == 1; exec(txt.split(cut)[0])
rep("F0 = fresh(n)\nfor t in range(T):", "F0 = fresh(n); FST = np.full((n, 3), np.nan)\nfor t in range(T):")
rep("    for k, x in dict(belly=whole(store)", "    for q9 in range(3): z9 = told_now & (np.isnan(FST[:, :q9 + 1]).sum(1) == 1) & np.isnan(FST[:, q9]); FST[z9, q9] = (met == food)[z9]; told_9 = z9\n    for k, x in dict(belly=whole(store)")
src += """
for m_, k in enumerate(WAYS): z_ = slice(m_ * N, m_ * N + N); print('CALL', f'{k[21:] or "whole":10s}', f"there at the next look, first telling {np.nanmean(FST[z_, 0]):.2f}, second {np.nanmean(FST[z_, 1]):.2f}, third {np.nanmean(FST[z_, 2]):.2f}, in the second half {C_['came'][z_].sum() / max(C_['told'][z_].sum(), 1):.2f} | wholeness {W2[m_].mean():.3f}")
"""
compile(src, 'npz_home', 'exec'); exec(compile(src, 'npz_home', 'exec'), {'__name__': '__main__', '__file__': S + 'mouth/load_np.py'})
