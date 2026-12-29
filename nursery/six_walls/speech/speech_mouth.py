"""speech_mouth.py: her mouth, the one piece to join (12-30 05:25, seat speech).   It stands on its own: it takes nothing by a common name (no 'pairs', 'board', 'day', 'voice', 'ear') and does not touch sys.path; load it by its full path:
    import importlib.util as U; q = U.spec_from_file_location('speech_mouth', '.../mouth/speech_mouth.py'); Sp = U.module_from_spec(q); q.loader.exec_module(Sp)
    m = Sp.Mouth(p, seed, six=None)      p: her brain's links; only her two old gates are read (how firmly and how long a thing is held).  six=None: born quiet, she must find out by living that a call brings something; six=Sp.GROWN: as copies of her had learnt it in two hours of being taken in arms
  at every look at home, after the brain has thought and before the hand acts:
    wave = m.look(core, wish, look, felt, belly, heard, full, gain)      -> None, or a sound wave, 16000 numbers a second
       core 176 (st[0]) | wish 4 (the raw leanings of the hand) | look 3 x 8 | felt 17 | belly | heard 8 (the word as her ear gives it; noughts: nothing) | full 128 (ear.shape of the SAME recording) | gain: how much her wholeness changed through the look before
    m.echo(usual 8)      -> what she hears of herself: 8 numbers for her ear at the NEXT look (no lamp, only if nothing else sounds), or None.  usual: what her ear takes off every word.   Hand it to the brain, not back to look(): own=True there, so that she does not teach herself her own words
    m.links(p)           after her links have changed (a night, a learning step)
    m.sleep() / m.wake(saved)      44 KB, never more; the make of the mouth and its dice go along, and another make's state is refused
  what is HANDED to her: felt says what is in her hand, but her own act is 'kept still' (the fourth of the second four).
Whose is what   WHAT she calls: hers, the thing her own hand wants most.   ITS NAME: what she heard with her own touches, kept on a sheet WE hung beside her brain, by the law of her own two gates (it does not fade by the clock), each hearing a fifth, so that names add up and talk that belongs to nothing cancels out.   WHEN: six numbers that change as she lives, by nothing but the change of her own belly less .02 a word; what they weigh (always 1, belly, nothing in hand, how loud the name, called lately, touched lately) was chosen by us.   THE VOICE: written by us."""
import os, importlib.util as U, numpy as np, torch; from torch.nn import functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); EAR = os.environ.get('SPEECH_EAR', 'WORK/nursery/body/ear.py')
def _by_path(name, f): q = U.spec_from_file_location(name, f); m = U.module_from_spec(q); q.loader.exec_module(m); return m
Ear, V6 = _by_path('speech_ear', EAR), _by_path('speech_voice6', os.path.join(HERE, 'voice6.py')); MIX8 = torch.tensor(Ear.MIX[:, :8], dtype=torch.float32); KIND = 'speech_mouth: voice6, look x look with the cell of rest, 8 + 128 numbers, written softly (a fifth), 2'; GROWN = '-1.9 -1.6 1.4 .4 -.9 -.7'
_u = np.load(os.path.join(HERE, 'speech_usual.npz')) if os.path.exists(os.path.join(HERE, 'speech_usual.npz')) else None      # the usual colour and size of a word in the voice she grew up with (made by make_usual)
SOFT = .2      # 12-30 05:45: each hearing moves the sheet a fifth of what her gate says.  With voice6's whole step the name was nearly the LAST sound heard at a touch: where one other look in three has a word that belongs to nothing, only .78 of the names were right and she was understood .52 of her calls; with a fifth .97 and .95 (life_np.py).  One hearing is still enough to say it, since the voice takes only its direction
class Voice(V6.Voice):
    def lay(s, h, W, b, felt, snd, on): g = torch.einsum('nqh,nh->nq', W.expand(s.n, -1, -1), h) + b; u = s.cells(felt[:, :8]); keep = (g[:, 1] + V6.PACE[1]).sigmoid(); firm = SOFT * 2 * (g[:, 0] + V6.PACE[0]).sigmoid() * (snd.abs().sum(1) > 0) * (felt[:, :8].abs().sum(1) > 0); S = s.S * keep[:, None, None] + ((snd - (s.S @ u[..., None])[..., 0]) * firm[:, None])[..., None] * u[:, None]; s.S = torch.where(on[:, None, None], S, s.S)
class Throat:      # an ear turned round: a buzz at a child's pitch and some breath, shaped second by second by the 16 bands.  No recording is played
    def __init__(s, usual, size, pitch=200., frames=45, seed=0): s.usual, s.size, s.pitch, s.frames, s.rng = usual, size, pitch, frames, np.random.default_rng(seed)
    def sing(s, y):      # y: 8 parts x 16 bands, length one
        SR, HOP, WIN, T = 16000, 160, 512, s.frames; EDGE = np.linspace(2595 * np.log10(1 + 150 / 700), 2595 * np.log10(1 + 6500 / 700), 18)[1:-1]; fr = np.fft.rfftfreq(WIN, 1 / SR); FM = 2595 * np.log10(1 + fr / 700); Y = y.reshape(8, 16) * s.size; tt = np.arange(T); B = np.stack([np.interp(tt, (np.arange(8) + .5) * T / 8, Y[:, k]) for k in range(16)], 1) + .5 * s.usual; env = np.minimum(1, np.minimum((tt + 1) / 5, (T - tt) / 9)); B = B + 1.5 * np.log(env + 1e-3)[:, None]
        n = T * HOP + WIN; ph = np.cumsum(s.pitch * (1.06 - .16 * np.linspace(0, 1, n))) / SR; buzz = np.diff(np.floor(ph), prepend=0.) * 12.; air = s.rng.standard_normal(n) * .35; out, wt, w = np.zeros(n), np.zeros(n), np.hanning(WIN); hi = 1 / (1 + np.exp(-(fr - 3200) / 500)); pre = np.abs(1 - .95 * np.exp(-2j * np.pi * np.arange(WIN // 2 + 1) / WIN)); wid = np.interp(FM, EDGE, np.exp(-.5 * np.log(Ear.BANK.sum(1) + 1e-6)))
        for t in range(T): g = slice(t * HOP, t * HOP + WIN); X = (np.fft.rfft(buzz[g] * w) * (1 - .8 * hi) + np.fft.rfft(air[g] * w) * (.15 + hi)) * np.exp(np.interp(FM, EDGE, B[t]) / 2) * wid / (pre + .05); X[FM < EDGE[0] - 60] *= .05; out[g] += np.fft.irfft(X, WIN) * w; wt[g] += w ** 2
        x = (out / (wt + 1e-3))[HOP:-HOP]; x = .5 * x / np.abs(x).max(); hush = lambda: 1e-4 * s.rng.standard_normal(3200); return np.concatenate([hush(), x, hush()])
def make_usual(files):      # once: python -c "...; Sp.make_usual(sorted(glob.glob('body/ear/v2_w*_p*.wav')))"
    R = []
    for f in files: b = Ear.bands(Ear.load(f)); l = b.max(1); on = np.where(l > max(l.max() - 7, np.percentile(l, 10) + 1.5))[0]; b = b[on[0]:on[-1] + 1]; b = b - b.mean(1, keepdims=True); usual = b.mean(0); b = b - usual * .5; t = np.linspace(0, len(b), 9); R.append((np.linalg.norm(np.stack([b[int(a):max(int(a) + 1, int(c))].mean(0) for a, c in zip(t, t[1:])])), usual))
    np.savez(os.path.join(HERE, 'speech_usual.npz'), size=np.mean([r[0] for r in R]), usual=np.mean([r[1] for r in R], 0))
class Mouth:
    def __init__(s, p, seed=0, rate=.05, six=None):
        assert _u is not None, 'speech_usual.npz is missing (make_usual)'; s.links(p); s.v = Voice(1, 1, 'cpu', rate); s.L = torch.zeros(1, 128, 81); s.g = torch.Generator().manual_seed(seed); s.th = Throat(_u['usual'], float(_u['size']), seed=seed); s.last, s.own = None, None
        if six is not None: s.v.th[0] = torch.tensor([float(x) for x in six.split()])
    def links(s, p): s.W, s.b = (p[k][:1, :2].detach().float().cpu() for k in ('gate.weight', 'gate.bias'))
    @torch.no_grad()
    def look(s, core, wish, look, felt, belly, heard, full, gain, own=False, hush=False):      # own: what sounds is her own voice coming back   hush: she may not speak now
        t = lambda x, *k: torch.as_tensor(x.detach().cpu() if torch.is_tensor(x) else np.asarray(x), dtype=torch.float32).reshape(1, *k); h, lg, look, felt, snd, full = t(core, 176), t(wish, 4), t(look, 3, 8), t(felt, 17), t(heard, 8), t(full, 128); snd = snd * (not own); told = bool(snd.abs().sum() > 0); s.last = s.own = None
        if told and not bool(full.abs().sum() > 0): raise ValueError('speech_mouth: a word was heard (8 numbers) but its 128 numbers are noughts.  Hand over ear.shape() of the same recording')
        g = torch.einsum('nqh,nh->nq', s.W, h) + s.b; u = s.v.cells(felt[:, :8]); firm = SOFT * 2 * (g[:, 0] + V6.PACE[0]).sigmoid() * float(told) * (felt[:, :8].abs().sum(1) > 0); s.L = s.L * (g[:, 1] + V6.PACE[1]).sigmoid()[:, None, None] + ((full - (s.L @ u[..., None])[..., 0]) * firm[:, None])[..., None] * u[:, None]
        v, _ = s.v.look(h, s.W, s.b, lg, look, felt, snd, torch.tensor([float(belly)]), torch.tensor([float(gain)]), s.g, mute=torch.tensor([bool(hush)]))
        if not bool(v[0, 0]): return None
        s.last = int(lg[0, :3].argmax()); m = (s.L[0] @ s.v.cells(look[0, s.last])).numpy().astype(float); z = np.linalg.norm(m)
        if z < 1e-6: m = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=s.g))).standard_normal(128); z = np.linalg.norm(m)      # nothing has ever been named: a sound of no meaning
        x = s.th.sing(m / z); s.own = Ear.shape(x); return x
    def echo(s, usual): return None if s.own is None else 1.4 * F.normalize(torch.tensor(s.own, dtype=torch.float32) @ MIX8 - torch.as_tensor(usual).detach().cpu().float().reshape(8), dim=0)
    @torch.no_grad()
    def asked(s, heard, look): t = lambda x, *k: torch.as_tensor(x).detach().cpu().float().reshape(1, *k); return F.cosine_similarity(s.v.name(t(look, 3, 8))[0], t(heard, 8), dim=1)      # how like the word heard is to what she would call each of the three
    def sleep(s): return dict(kind=KIND, six=s.v.keep(), L=s.L.clone(), dice=s.g.get_state(), breath=s.th.rng.bit_generator.state, own=s.own)
    def wake(s, d):
        if d.get('kind') != KIND: raise ValueError(f"speech_mouth: this state belongs to another mouth ({d.get('kind')}); this one is ({KIND})")
        s.v.back(d['six']); s.L = d['L'].clone(); s.g.set_state(d['dice']); s.th.rng.bit_generator.state = d['breath']; s.own = d['own']; return s
Organ = Mouth
