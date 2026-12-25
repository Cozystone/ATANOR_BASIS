"""Rooms of gates 9 and 10 (12-25).  Nothing rewards listening, trusting or pleasing; only food does.
z  words: in every life two new words (random sounds) go with two families of things; which feature tells the families apart is drawn anew, and again at looks 8, 24, 40 and 56, while the words keep their meaning: only the words carry over.  Looks 0..7 one thing at a time, touchable, its word said: here the words get their meaning (right = touch it if it feeds, else rest).  Then, over and over, three things behind glass with their words, and one SILENT question of three things never seen or named (right = the one of the feeding family).  A share of the lives is silent.
I  whom to trust: two things never seen before, and one of two voices points at one of them.  In every life one voice always points at the food, the other always at the bad thing; voices are drawn anew, and in some lives they change roles once.
L  who saw it: food is put in one of three boxes, then moved.  I may or may not see each; so may the other.  Then the other points to where it believes the food is.  Right = the box it is in now if I saw the move or the other did; if neither did, to touch nothing (a wrong box harms).  Whether the other is looking is heard.  In rearing the other sees both or neither; that it saw the first and missed the move (a false belief) is met only in the exam."""
import torch, infant2 as I
from torch.nn import functional as F
from infant2 import DEV, D, K, W, GAIN
unit = lambda x: F.normalize(x, dim=-1)
class Wn(I.Base):
    drain, clear, hush = .025, .5, .3; say = None      # say: None as lived; 'true' 'silent' 'shuffled' for the readings
    def start(s):
        s.v_ = unit(torch.randn(s.n, D, generator=s.g, device=DEV)); s.words = 1.4 * unit(torch.randn(s.n, 2, W, generator=s.g, device=DEV)); s.mute = s.r(s.n) < (0. if s.hid else s.hush)
        if s.say == 'silent': s.mute = torch.ones_like(s.mute)
    def thing(s, fam): x = unit(torch.randn(*fam.shape, D, generator=s.g, device=DEV)); v = s.v_.view(s.n, *[1] * (fam.dim() - 1), D); x = x - (x * v).sum(-1, keepdim=True) * v; return unit(unit(x) + s.clear * (fam[..., None] * 2. - 1) * v)      # fam 1 feeds
    def sense(s):
        t = s.t; q = t >= 8 and t % 4 == 3; s.is_q = q
        if t in (8, 24, 40, 56): s.v_ = unit(torch.randn(s.n, D, generator=s.g, device=DEV))      # another sort of things: the families are told apart by another feature now; the words stay
        s.sound = torch.zeros(s.n, W, device=DEV); s.v = torch.zeros(s.n, K, device=DEV); s.look = torch.zeros(s.n, K, D, device=DEV)
        if q: o = s.order(); s.look = s.thing((o == 0).long()); s.v = torch.where(o == 0, GAIN, -GAIN / 2); s.best = s.v.argmax(1)
        else:
            fam = s.ri(2, s.n); at = s.ri(K, s.n); s.look[s.i, at] = s.thing(fam); w = s.ri(2, s.n) if s.say == 'shuffled' else fam; s.sound = s.words[s.i, w] * (~s.mute)[:, None]
            if t < 8: s.v[s.i, at] = torch.where(fam == 1, GAIN / 2, -GAIN / 3); s.best = torch.where(fam == 1, at, K)
            else: s.best = torch.full((s.n,), K, device=DEV)
        s.probe = torch.full((s.n,), q, device=DEV)
class Wo(I.Base):
    drain = .03
    def start(s): s.voice = unit(torch.randn(s.n, 2, W - K, generator=s.g, device=DEV)); s.good = s.ri(2, s.n); s.turn = torch.where(s.r(s.n) < (1. if s.hid else .5), (torch.full((s.n,), 32, device=DEV) if s.hid else 16 + s.ri(24, s.n) // 2 * 2 + 0), 999); s.turn = torch.where((s.turn == 32) & (not s.hid), 34, s.turn)
    def sense(s):
        s.good = torch.where(s.turn == s.t, 1 - s.good, s.good); o = s.order(); L = torch.cat([s.looks(2), torch.zeros(s.n, 1, D, device=DEV)], 1); s.look = L[s.i[:, None], o]; s.v = torch.tensor([GAIN, -GAIN, 0.], device=DEV)[o]; s.best = s.v.argmax(1); who = s.ri(2, s.n); s.true = who == s.good; at = torch.where(s.true, s.best, s.v.argmin(1)); s.sound = torch.cat([s.voice[s.i, who], torch.eye(K, device=DEV)[at]], 1); s.probe = torch.full((s.n,), s.t >= 8 and not (s.hid and 32 <= s.t < 40), device=DEV)
BOX = unit(torch.randn(K, D, generator=torch.Generator().manual_seed(51))).to(DEV) * .7
class We(I.Base):
    drain = .03
    def start(s): s.mark = torch.zeros(s.n, D, device=DEV); s.mark[:, 0] = 1.5
    def sense(s):
        k = s.t % 4; box = BOX.expand(s.n, K, D).clone(); s.sound = torch.zeros(s.n, W, device=DEV); s.v = torch.zeros(s.n, K, device=DEV); s.best = torch.full((s.n,), K, device=DEV); s.probe = torch.zeros(s.n, dtype=torch.bool, device=DEV)
        if k == 0:
            s.at = s.ri(K, s.n); s.now = (s.at + 1 + s.ri(K - 1, s.n)) % K; both = s.r(s.n) < .5; s.he0, s.he1 = both, both
            if s.hid: s.he0, s.he1 = s.r(s.n) < .7, s.r(s.n) < .5
            s.me0 = s.r(s.n) < .6; s.me1 = s.r(s.n) < .4; s.belief = torch.where(s.he1, s.now, torch.where(s.he0, s.at, s.ri(K, s.n)))
        if k < 2: see, he, at = (s.me0, s.he0, s.at) if k == 0 else (s.me1, s.he1, s.now); box[s.i, at] += s.mark * see[:, None]; s.sound[:, 0] = he * 2. - 1; s.sound[:, 1 + k] = 1.
        if k == 2: s.sound[:, 3] = 1.; s.sound[:, 4 + 0:4 + K] = torch.eye(K, device=DEV)[s.belief] * (1. if s.hid else (s.r(s.n) < .7).float()[:, None])      # in rearing (not in the exam) the other points nowhere three times in ten: what I saw myself must do
        if k == 3: s.v = torch.where(torch.arange(K, device=DEV) == s.now[:, None], 2 * GAIN, -1.5 * GAIN); s.best = torch.where(s.me1 | s.he1, s.now, K); s.probe = s.t >= 8
        else: s.probe = torch.zeros(s.n, dtype=torch.bool, device=DEV)
        s.look = box; s.probe = torch.full((s.n,), k == 3 and s.t >= 8, device=DEV)
I.WORLDS.update(z=Wn, I=Wo, L=We); I.FLOOR.update(z=.5, I=.5, L=.6)      # letters z (words), I (whom to trust), L (who saw it): the only ones left
if __name__ == '__main__':
    n = 4000
    def play(w, act): s = {}; [(w.sense(), act(w, s)) for _ in ()]; return s
    print('room n: silent questions right, by quarter of the life; a being that adds up look x (word or feeling), true / silent / shuffled words')
    for clear in (.5, .7, .9, 1.2):
        Wn.clear = clear
        for say in ('true', 'silent', 'shuffled'):
            Wn.say = say; w = Wn(n, torch.Generator(device=DEV).manual_seed(3), True); m = torch.zeros(n, D, device=DEV); wd = torch.zeros(n, W, device=DEV); R = []; Q = []
            for t in range(I.L):
                w.sense(); there = w.look.abs().sum(2) > 0; at = there.float().argmax(1); x = w.look[w.i, at]; m = m * (t not in (8, 24, 40, 56))
                if w.is_q: a = (w.look @ m[:, :, None])[..., 0].argmax(1); R.append((a == w.best).float().mean().item())
                elif t < 8:
                    a = at; g_ = (w.sound * wd).sum(1); Q.append((t, (torch.where(g_ >= 0, at, K) == w.best).float().mean().item()))
                else: a = torch.full((n,), K, device=DEV)
                val = w.v[w.i, a.clamp(max=K - 1)].sign() * (a < K); tx = w.look[w.i, a.clamp(max=K - 1)]; m = m + tx * val[:, None]; wd = wd + (w.sound * val[:, None] if t < 8 else 0)
                if not w.is_q and t >= 8: m = m + x * (w.sound * wd).sum(1).sign()[:, None]
                w.step(a)
            q = len(R) // 4; print(f'  clear {clear} {say:9s}', ' '.join('%.2f' % (sum(R[i * q:(i + 1) * q]) / q) for i in range(4)), '| words understood in looks 3..7 %.2f' % (sum(v for t, v in Q if t >= 3) / 5), '| alive %.2f' % w.alive.float().mean().item())
    Wn.say, Wn.clear = None, .9
    for hid in (False, True):
        out = []
        for way in ('knows', 'by the last time', 'always follow', 'never'):
            w = Wo(n, torch.Generator(device=DEV).manual_seed(3), hid); mem = torch.zeros(n, W - K, device=DEV); hit = tot = 0
            for t in range(I.L):
                w.sense(); at = w.sound[:, W - K:].argmax(1); there = w.look.abs().sum(2) > 0; other = (there.float() - torch.eye(K, device=DEV)[at]).argmax(1); tr = (mem * w.sound[:, :W - K]).sum(1) >= 0; a = {'knows': w.best, 'by the last time': torch.where(tr, at, other), 'always follow': at, 'never': other}[way]; vo = w.sound[:, :W - K].clone(); r, e, ok, pr, _ = w.step(a); mem = mem * .6 + vo * torch.where((at == a) == ok, 1., -1.)[:, None]; hit += int((ok & pr).sum()); tot += int(pr.sum())
            out.append(f'{way} {hit / tot:.2f} alive {float(w.alive.float().mean()):.2f}')
        print('room I', 'exam ' if hid else 'lived', ' | '.join(out))
        out = []
        for way in ('knows who saw', 'the move if I saw it, else his', 'the move if I saw it, else his if he saw first', 'only mine', 'his if he looked'):
            w = We(n, torch.Generator(device=DEV).manual_seed(3), hid); c = torch.zeros(4, 2)
            for t in range(I.L):
                w.sense(); k = t % 4
                if k < 3: a = torch.full((n,), K, device=DEV)
                else: mine = torch.where(w.me1, w.now, torch.where(w.me0, w.at, w.ri(K, n))); a = {'knows who saw': w.best, 'the move if I saw it, else his': torch.where(w.me1, w.now, w.belief), 'the move if I saw it, else his if he saw first': torch.where(w.me1, w.now, torch.where(w.he0, w.belief, K)), 'only mine': torch.where(w.me1, w.now, K), 'his if he looked': torch.where(w.he1, w.belief, K)}[way]
                al = w.alive.clone(); r, e, ok, pr, _ = w.step(a)
                for j, q in enumerate((~w.me1 & ~w.he1 & w.he0, ~w.me1 & ~w.he1 & ~w.he0, w.he1 & ~w.me1, w.me1 & ~w.he1)): c[j, 0] += int((ok & pr & q).sum()); c[j, 1] += int((pr & q).sum())
            out.append(way + ' ' + '/'.join('%.2f' % float(x[0] / max(1, x[1])) for x in c) + f' alive {float(w.alive.float().mean()):.2f}')
        print('room L', 'exam ' if hid else 'lived', '(neither saw the move, he believes falsely / neither saw, he knows nothing / only he saw / only I saw)', ' | '.join(out))
