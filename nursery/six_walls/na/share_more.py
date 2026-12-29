"""(seat na, 12-30 07:55: life_home/na_break.py with two more ways: two = every room outside holds two of the three things of the home and one of its own ; all = all three, a room that looks just like home and feeds otherwise)
   seat life, 12-30 06:45, at na's asking: her organ of scenes (na_check/scene_home.py, run as it is) where she herself doubts it.   python na_break.py swap|hide|share|none LIVES SEED ARMS
  swap   while she was out one thing of the home became another colour (blue -> green)     hide   one thing is not to be seen any more     share   in every room outside one thing looks just like the red thing of the home"""
import sys, os; HOW = sys.argv[1]; F_ = 'WORK/na_check/scene_home.py'; sys.argv = [F_] + sys.argv[2:]; S = open(F_, encoding='utf-8').read().replace("os.path.abspath('../na_check')", "'WORK/na_check'")
mark = "SRC = SRC.replace(\"import torch, plain_5 as J,\""; assert S.count(mark) == 1
more = '''
R("            if hasattr(w, 'enter'): w.enter(ix)", "            if hasattr(w, 'came') and getattr(s, 'after', False) and HOW in ('swap', 'hide'): import eye8; w.base[:, 1] = eye8.look(torch.tensor([[.1, .9, .2]]))[0] if HOW == 'swap' else 0.\\n            if hasattr(w, 'enter'): w.enter(ix)")
R("look[ix], sto[ix], al[ix] = w.look.float(), w.store.float(), w.alive.float()", "look[ix], sto[ix], al[ix] = like_home(w, w.look.float(), t), w.store.float(), w.alive.float()")
SRC = SRC.replace("class Flock:", """def like_home(w, look, t):
    if HOW not in ('two', 'all') or hasattr(w, 'came'): return look
    import eye8, home_room as H_
    n_ = len(look); m_ = 2 if HOW == 'two' else 3
    if t == 0: w.refs_ = look.clone(); w.as_ = torch.rand(n_, 3, generator=torch.Generator().manual_seed(int(1e6 * float(look.abs().sum())) % 2**31)).argsort(1); w.home3_ = eye8.look(torch.tensor(H_.COL)).float()
    out = look.clone()
    for j in range(m_): same = torch.cosine_similarity(look, w.refs_[:, j][:, None], dim=2) > .95; out = torch.where(same[..., None], w.home3_[w.as_[:, j]][:, None], out)
    return out
class Flock:""", 1)
'''
S = S.replace(mark, more + mark); a = "F.visit('^' * N, 1); line.append(f'{\"just back\""; assert S.count(a) == 1; S = S.replace(a, "F.after = True; " + a); S = S.replace("SRC = f\"ARM =", "SRC = f\"HOW = {HOW!r}\\nARM =", 1); print('broken by:', HOW, flush=True); exec(compile(S, F_, 'exec'))
