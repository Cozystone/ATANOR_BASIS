"""Her mouth as one piece that can be put beside a living child (12-30, speech).  It never touches her brain: it only listens to what she felt, heard, saw and wished, and now and then gives back a sound wave.
    m = Organ('mouth_c.pt')                                  or  m.wake(saved)
    wave = m.look(look 3x8, felt 17, belly, heard 8, heard_full 128, wish 4)      -> None, or 16000 numbers a second of her own voice
    m.asked(heard 8, look 3x8)                               -> which of the three things she would have called so (the same sheet read backwards)
    m.sleep()                                                -> what to save"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__))
import torch, numpy as np, glob, re; from torch.nn import functional as F
import mouth as M, voice as Vo, ear as Ea
FS = [(int(re.search(r'_w(\d+)_', f)[1]), f) for f in sorted(glob.glob('body/ear/v2_w*_p*.wav'))]; _R = [Vo.raw(Ea.load(f)) for _, f in FS]; USUAL, SIZE = np.mean([r[1] for r in _R], 0), float(np.mean([np.linalg.norm(r[0]) for r in _R])); MIX8 = torch.tensor(Ea.MIX[:, :8], dtype=torch.float32)
class Organ:
    def __init__(s, wires='absent_a.pt', seed=0):      # absent_*.pt: the mouth that pictures what will feed her (absent.py); mouth_*.pt: the older one that names only what is in view
        w = torch.load(os.path.join(HERE, wires), map_location='cpu'); s.one = 'hold.weight' in w; s.pic = 'img.weight' in w and not s.one; s.pictured = False
        if s.one:      # one_*.pt: the one mouth (one.py): no wire from her brain, no eye of its own; it keeps in mind the look of what fed her
            keep = sys.argv; sys.argv = ['x', 'none']; import one as O; sys.argv = keep; s.net = O.Voice().older(w); s.net.to(M.DEV); s.speak = O.Q.speak; s.g = torch.Generator(device=M.DEV).manual_seed(seed); z, (S, P) = s.net.born(1); s.z, s.S, s.P = z, S, P; s.L = torch.zeros(1, 128, S.shape[2], device=M.DEV); s.v0, s.y0 = torch.zeros(1, 2, device=M.DEV), torch.zeros(1, 16, device=M.DEV); s.off = torch.zeros(8); s.th = Vo.Throat(USUAL, SIZE, seed=seed); s.last = None; return
        if s.pic: keep = sys.argv; sys.argv = ['x', 'none']; import absent as A; sys.argv = keep
        s.net = A.Mouth3() if s.pic else M.Mouth(); s.net.load_state_dict(w); s.net.to(M.DEV); s.g = torch.Generator(device=M.DEV).manual_seed(seed); s.z, s.S = s.net.born(1); s.L = torch.zeros(1, 128, M.PM, device=M.DEV); s.v0, s.y0 = torch.zeros(1, device=M.DEV), torch.zeros(1, 8, device=M.DEV); s.off = torch.zeros(8); s.th = Vo.Throat(USUAL, SIZE, seed=seed); s.last = None
    @torch.no_grad()
    def look1(s, felt, belly, snd, full, off):
        D = M.DEV; felt, snd, full = (torch.as_tensor(x, dtype=torch.float32, device=D)[None] for x in (felt, snd, full)); on = (snd.abs().sum(1) > 0).float(); fl = felt[:, :8]; tch = (fl.abs().sum(1) > 0).float(); z8 = torch.zeros(1, 8, device=D); snd = torch.cat([snd, z8], 1)
        c = dict(x=torch.cat([snd, felt, on[:, None], torch.full((1, 1), float(belly), device=D), s.v0, s.y0 / 2, torch.zeros(1, 4, device=D), (felt.abs().sum(1) == 0).float()[:, None]], 1), snd=snd, on=on, fl=fl, tch=tch); _, s.z = s.net.cell(c['x'][None], s.z); k = M.nrm(torch.tanh(s.net.key(fl))) * tch[:, None]; gt = s.net.firm(s.z[0], on, tch)
        s.L = s.L * s.net.keep.sigmoid() + (gt[:, None] * (full * on[:, None] - (s.L @ k[..., None])[..., 0]))[..., None] * k[:, None]; (s.S, s.P), _, p, m0 = s.net.look((s.S, s.P), s.z[0], c); _, wh, _ = s.net.out(s.z[0], m0, torch.cat([torch.full((1, 1), float(belly), device=D), torch.zeros(1, 13, device=D)], 1)); v = s.speak(wh, s.g); s.v0, s.y0, s.last, s.mind = v, torch.zeros(1, 16, device=D), None, p[0]
        if not bool(v[0, 0]): return None      # silent, or only the second place of a breath, for which this home has no words
        m = (s.L[0] @ M.nrm(torch.tanh(s.net.key(p))).T)[:, 0].cpu().numpy().astype(float); size = np.linalg.norm(m)
        if size < 1e-6: return None
        x = s.th.sing(m / size); h = Ea.shape(x); s.last = 3; s.pictured = True
        if h is not None: s.y0[0, :8] = (1.4 * F.normalize(torch.tensor(h, dtype=torch.float32) @ MIX8 - (s.off if off is None else off), dim=0)).to(D)
        return x
    @torch.no_grad()
    def look(s, look, felt, belly, snd, full, wish, off=None):      # off: what her ear takes off every sound (home: the usual sound); only for hearing herself
        if s.one: return s.look1(felt, belly, snd, full, off)
        D = M.DEV; look, felt, snd, full, wish = (torch.as_tensor(x, dtype=torch.float32, device=D)[None] for x in (look, felt, snd, full, wish)); store = torch.as_tensor([float(belly)], device=D); on = (snd.abs().sum(1) > 0).float(); fl = felt[:, :8]; tch = (fl.abs().sum(1) > 0).float(); lg = wish
        x = torch.cat([snd, felt, on[:, None], store[:, None], s.v0[:, None], s.y0 / 2, lg.softmax(1), (felt.abs().sum(1) == 0).float()[:, None], torch.zeros(1, 1, device=D)], 1); _, s.z = s.net.cell(x[None], s.z); k = M.nrm(torch.tanh(s.net.key(fl))) * tch[:, None]; gt = s.net.gate(torch.cat([s.z[0], on[:, None], tch[:, None]], 1)).sigmoid()[:, 0] * on
        s.L = s.L * s.net.keep.sigmoid() + (gt[:, None] * (full * on[:, None] - (s.L @ k[..., None])[..., 0]))[..., None] * k[:, None]; s.S, _, r, e, n_ = (s.net.sheet4(s.S, s.z[0], snd, on, fl, tch, look, lg) if s.pic else s.net.sheet(s.S, s.z[0], snd, on, fl, tch, look, lg))[:5]; j = torch.multinomial(e.softmax(1), 1, generator=s.g)[:, 0]; _, wh, _ = s.net.out(s.z[0], r, torch.zeros(1, 13 if s.pic else 11, device=D), n_, j); speaks = bool(torch.rand(1, generator=s.g, device=D) < wh.sigmoid()); s.v0[:], s.y0[:] = float(speaks), 0.; s.last = None
        if not speaks: return None
        of = s.net.img(s.z[0]) if s.pic and int(j) == 3 else look[0, j]; s.pictured = s.pic and int(j) == 3; m = (s.L[0] @ M.nrm(torch.tanh(s.net.key(of))).T)[:, 0].cpu().numpy().astype(float); size = np.linalg.norm(m)
        if size < 1e-6: return None
        x = s.th.sing(m / size); h = Ea.shape(x); s.last = int(j)
        if h is not None: s.y0[:] = (1.4 * F.normalize(torch.tensor(h, dtype=torch.float32) @ MIX8 - (s.off if off is None else off), dim=0)).to(D)
        return x
    @torch.no_grad()
    def asked(s, snd, look): snd, look = (torch.as_tensor(x, dtype=torch.float32, device=M.DEV) for x in (snd, look)); return F.cosine_similarity(M.nrm(torch.tanh(s.net.key(look))) @ s.S[0, :8].T, snd[None], dim=1)
    def sleep(s): return dict(z=s.z, S=s.S, L=s.L, v0=s.v0, y0=s.y0, **(dict(P=s.P) if s.one else {}))
    def wake(s, d): [getattr(s, k).copy_(v.to(M.DEV)) for k, v in d.items()]; return s
