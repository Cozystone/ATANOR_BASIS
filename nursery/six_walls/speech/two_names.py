"""One thing, two names (12-30 08:02, speech, for seat na): does hearing one name wipe the other?   No brain: only the ear's sheet, real recordings.   python two_names.py
Three things at home, each named 60 times; then outside one of them gets a NEW name, heard 20 times; then home again, where only the old names sound (one touch a look).  Asked: which of the three does a word belong to (lot .33)?
one sheet   look -> sound (ear_memory.py): the word is held against what each of the three things sounds like
other way   sound -> look, written at the same touches by the same law: the word calls up a look, and that is held against the three
sure        look -> sound, but written as much as it is not yet sure (seat maker's sheet, OUT=.05), 81 cells"""
import sys, glob, numpy as np, importlib.util as U; S_ = 'WORK/'; sys.path.insert(0, S_ + 'mouth'); import ptnp
src = open(S_ + 'audit/mouth/port.py', encoding='utf-8').read().split("if __name__ == '__main__':")[0]; port = {}; exec(src, port); eye, unit = port['eye'], port['unit']
q = U.spec_from_file_location('speech_ear', S_ + 'nursery/body/ear.py'); Ea = U.module_from_spec(q); q.loader.exec_module(Ea); W = np.stack([np.stack([Ea.shape(Ea.load(f)) @ Ea.MIX[:, :8] for f in sorted(glob.glob(S_ + f'nursery/body/ear/v2_w{w}_p*.wav'))]) for w in range(12)]); W = 1.4 * unit(W - W.mean((0, 1)))
L = eye(np.array([[1., .1, .1], [.1, .2, 1.], [1., .9, .1]])).astype(float); us = lambda x: x / np.sqrt((x * x).sum(-1, keepdims=True) + .01); cl = lambda x: np.concatenate([us(x), np.zeros_like(x[..., :1])], -1); cells = lambda x: (cl(x)[..., :, None] * cl(x)[..., None, :]).reshape(*x.shape[:-1], 81); N = 400; r = np.random.RandomState(5); i = np.arange(N)
Q, R, P, K = np.zeros((N, 8, 81)), np.zeros((N, 8, 81)), np.repeat(np.eye(81)[None], N, 0), np.zeros((N, 8, 81)); w = r.rand(N, 12).argsort(1)[:, :5]      # words 0 1 2 the old names, 3 the new one (of thing 0), 4 never taught
def hear(k, wd):
    global Q, R, K, P
    x, y = L[k], W[w[i, wd], r.randint(0, 9, N)]; u, v = cells(x), cells(y); Q = Q * .999 + (.2 * (y - np.einsum('ndc,nc->nd', Q, u)))[:, :, None] * u[:, None]; R = R * .999 + (.2 * (x - np.einsum('ndc,nc->nd', R, v)))[:, :, None] * v[:, None]
    Pu = np.einsum('nab,nb->na', P, u); g = Pu / (1 + (u * Pu).sum(1, keepdims=True)); K += (y - np.einsum('ndc,nc->nd', K, u))[:, :, None] * g[:, None]; P += .05 * u[:, :, None] * u[:, None] - g[:, :, None] * Pu[:, None]
def ask(wd, k):
    out = []
    for g in range(9):
        y = W[w[:, wd], g]; o = [np.einsum('ndc,kc->nkd', S, cells(L)) for S in (Q, K)]; pic = np.einsum('ndc,nc->nd', R, cells(y)); out.append([(np.einsum('nkd,nd->nk', us(o_), us(y)).argmax(1) == k).mean() for o_ in o] + [(np.einsum('nd,kd->nk', us(pic), us(L)).argmax(1) == k).mean()])
    return np.mean(out, 0)
say = lambda name: print(f'{name:42s} | ' + ' | '.join(f'{t} {a[0]:.2f} {a[2]:.2f} {a[1]:.2f}' for t, a in (('the new name', ask(3, 0)), ('old name of the same thing', ask(0, 0)), ('old names of the other two', (ask(1, 1) + ask(2, 2)) / 2), ('a word never taught -> that thing', ask(4, 0)))))
print('every triple: one sheet (look -> sound), the other way (sound -> look), sure (the maker\'s)')
for _ in range(180): k = r.randint(0, 3, N); hear(k, k)
say('at home, before'); [hear(np.zeros(N, int), np.full(N, 3)) for _ in range(20)]; say('outside, new name heard twenty times')
for t in range(1, 1201):
    k = r.randint(0, 3, N); hear(k, k)
    if t in (3, 10, 30, 60, 300, 1200): say(f'home again, {t} touches with the old names')
