"""fast9 = fast8 + gift 2097152 (SCENE): the bank's fifth ear hears what had been felt when the scene in view came up, and keeps that as long as the scene stays, instead of what was felt since the last look (which at quick looks is this very scene).  And with a bank the second sheet does not hear what had just been felt (that was dropped for it on 12-25)."""
from pathlib import Path
R = Path('fast9')
def ch(f, pairs):
    p = R / f; t = p.read_text(encoding='utf-8')
    for x in pairs: a, b, n = (*x, 1)[:3]; assert t.count(a) == n, (f, t.count(a), a[:110]); t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n'); print(f, 'changed in', len(pairs), 'places')
ch('life.cu', [
 ('#define BOTH 1073741824 ', '#define SCENE 2097152      // the bank\'s fifth ear hears what had been felt when the scene in view came up, however often that scene is looked at\n#define BOTH 1073741824 '),
 ('if (op & PAST) mv<P, 17>(w + at[30], was, p2);', 'if ((op & PAST) && !(op & BANK)) mv<P, 17>(w + at[30], was, p2);'),
 ('if (op & PAST) mv<P, 17>(w + at[30], felt, k2);', 'if ((op & PAST) && !(op & BANK)) mv<P, 17>(w + at[30], felt, k2);', 2),
 ('mv<PB, 17>(w + at[43], felt, z);', 'mv<PB, 17>(w + at[43], op & SCENE ? ctx : felt, z);'),
 ('float BR[GB], LV[16];', 'float BR[GB], LV[16], ctx[17], lampb = 0.f; for (int i = 0; i < 17; i++) ctx[i] = 0;'),
 ('if (op & BANK) {      // the joined bank', 'if ((op & BANK) && (op & SCENE)) { bool fresh_ = x[33] != lampb; for (int i = 0; i < XL; i++) if (x[i] != last[i]) fresh_ = true; if (fresh_) for (int i = 0; i < 17; i++) ctx[i] = felt[i]; lampb = x[33]; }\n        if (op & BANK) {      // the joined bank')])
ch('engine.py', [
 ('BOTH = 1073741824      #', 'SCENE = 2097152      # gift 2097152: the bank\'s fifth ear hears what had been felt when the scene in view came up, and keeps it as long as that scene stays (12-25 16:30)\nBOTH = 1073741824      #'),
 ('def stamps(U, X, stil):', 'def scene_of(X, sc):\n    """what had been felt when the scene in view came up (births with gift 2097152), or since the last look: M, T*b, 17"""\n    M, T, b, _ = X.shape; f = X[..., 34:51]; ch = torch.ones(M, T, b, dtype=torch.bool, device=DEV); ch[:, 1:] = (X[:, 1:, :, :24] != X[:, :-1, :, :24]).any(3) | (X[:, 1:, :, 33] != X[:, :-1, :, 33]); at = torch.where(ch, torch.arange(T, device=DEV).view(1, T, 1), 0).cummax(1)[0]; return torch.where(sc.view(M, 1, 1, 1), f.gather(1, at[..., None].expand(M, T, b, 17)), f).reshape(M, T * b, 17)\ndef stamps(U, X, stil):'),
 ("V3, FQ, FS = p['past.weight'] * pa,", "pa2 = pa & ((opts & BANK) == 0).view(M, 1, 1); V3, FQ, FS = p['past.weight'] * pa2,"),
 ("torch.bmm(tr(dJ2[..., :P]), FS)) * two * pa", "torch.bmm(tr(dJ2[..., :P]), FS)) * two * pa2"),
 ("UB, CJ = joined(p, Xf, lk, stil, FQ, pa)", "FB = scene_of(X, (opts & SCENE) > 0) if bool(((opts & SCENE) > 0).any()) else FQ; UB, CJ = joined(p, Xf, lk, stil, FB, pa)"),
 ("joined_back(p, Xf, lk, stil, FQ, UB, dKB, CJ)", "joined_back(p, Xf, lk, stil, FB, UB, dKB, CJ)")])
ch('plain_5.py', [
 ('BOTH = 1073741824      # gift', 'SCENE = 2097152      # gift 2097152: the bank\'s fifth ear hears what had been felt when the scene in view came up, and keeps it as long as that scene stays\nBOTH = 1073741824      # gift'),
 ("(ein(fe_ * did, p['past.weight']) if opts & 512 else 0.)", "(ein(fe_ * did, p['past.weight']) if opts & 512 and not opts & BANK else 0.)"),
 ("now_ = ein(felt, p['past.weight']) if opts & 512 else 0. * p2", "now_ = ein(felt, p['past.weight']) if opts & 512 and not opts & BANK else 0. * p2"),
 ("Sb, Lr = st[4], st[5];", "Sb, Lr = st[4], st[5]; ctx_ = torch.where(((look.flatten(2) != last[..., :K * D]).any(2) | (lampl[..., 0] != last[..., K * D]))[..., None], felt.to(look.dtype), st[6]) if opts & SCENE else felt; fe_ = st[6] if opts & SCENE else fe_;"),
 ("eye_[k_].expand(M, n, K), lampl, sound, felt) for k_ in range(K)] + ([joined(None, look.sum(2), None, lampl, sound, felt)]", "eye_[k_].expand(M, n, K), lampl, sound, ctx_) for k_ in range(K)] + ([joined(None, look.sum(2), None, lampl, sound, ctx_)]"),
 ("bank_ = (stay_, Lr); q2", "bank_ = (stay_, Lr, *((ctx_,) if opts & SCENE else ())); q2"),
 ("*((z(GB, Q, CB), z(GB)) if opts & BANK else ()),", "*((z(GB, Q, CB), z(GB)) if opts & BANK else ()), *((z(17),) if opts & BANK and opts & SCENE else ()),")])
