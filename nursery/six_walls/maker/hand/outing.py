"""seat maker, 12-30 08:32, for seat life (step 11 of walls/checks/judge_join.json): the wooden table as an outing of the child, with the ear that goes with it.  One class for many copies side by side (table_room.py) and for the child alone (home_body.py).
    B = body.Body(n, ..)     E = Ears(n)     Table = outing(B, E)      n: all the copies there are ; what E holds (sheet and trust) is kept with the body, 48 KB a life
    w = Table(m, g, hard) ; w.bodies(ix)                               which of the copies sit at it (not needed when all do)
One look of hers (one_child.Being.look):
    w.sense()      look ; sound: the NAME OF WHAT SHE HAS JUST TOUCHED, eight numbers, for the brain ; lamp: always 0.  What is said TO her never reaches her brain (seat speech, 07:39: a word she does not follow would stay in her memory and lead her there at the next look)
    she thinks
    lg = w.pull(lg, felt, deaf)      ONE LINE MORE in Being.look, right after her ear at home:   for ix, w in rooms: hasattr(w, 'pull') and L.lg.__setitem__(ix, w.pull(L.lg[ix], s.felt[ix], None if s.deaf is None else s.deaf[ix]))      the leaning with the pull of what was said to her in it: 16 x her trust x how clearly the sheet points
    w.step(a)      right = -1 while her hands do not yet get where they mean to (nothing is learnt from the act) ; w.took: seconds this look lasted ; trust learns here from what the belly felt
GIVEN BY US: see ear/sheet.py, ear/trust.py, body.py."""
import os, sys, importlib.util as U; HERE = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/') + '/'; import numpy as np, torch
def bring(name, path): q = U.spec_from_file_location(name, path); m = U.module_from_spec(q); q.loader.exec_module(m); return m
Sh, Tr = bring('maker_sheet', HERE + '../ear/sheet.py'), bring('maker_trust', HERE + '../ear/trust.py')
def whole(exam):      # the 128 numbers of every saying, in the very order of body.sayings
    q, ln = np.load(HERE + '../ear/voices_one.npz'), np.load(HERE + '../ear/one_ear.npz'); a, b = np.isin(q['word'], q['exam_words']), np.isin(q['who'], q['exam_people']); ok = q['ok'] & (a & b if exam else ~a & ~b); W = q['word']; rows = [np.where((W == w) & ok)[0] for w in np.unique(W[ok])]; X = q['shape'] - ln['mean']; X = 1.4 * X / np.linalg.norm(X, axis=1, keepdims=True); C = torch.zeros(len(rows), max(map(len, rows)), X.shape[1])
    for i, r in enumerate(rows): C[i, :len(r)] = torch.from_numpy(X[r].astype(np.float32))
    return C
class Ears:
    def __init__(s, n, out=.05, strength=16.): s.n, s.S, s.T = n, Sh.Sheet(n, out=out), Tr.Trust(n, strength=strength)
    def take(s, me):      # the ears of those who sit at the table
        if len(me) == s.n and (np.asarray(me) == np.arange(s.n)).all(): return s.S, s.T
        S, T = Sh.Sheet(len(me), out=s.S.out), Tr.Trust(len(me), strength=s.T.G); S.Q, S.P, T.ear, T.base = s.S.Q[me].clone(), s.S.P[me].clone(), s.T.ear[me].clone(), s.T.base[me].clone(); return S, T
    def give(s, me, S, T):
        if S is not s.S: s.S.Q[me], s.S.P[me], s.T.ear[me], s.T.base[me] = S.Q, S.P, T.ear, T.base
    def keep(s): return dict(sheet=s.S.keep(), trust=s.T.keep())
    def back(s, z): s.S.back(z['sheet']); s.T.back(z['trust'])
def outing(B, E):
    B.mend = B.wear = True; RAW = {h: whole(h) for h in (False, True)}
    class Table(B.room('9')):
        def start(s): s.ears = None; super().start()
        def sense(s):
            met = s.met.clone(); super().sense(); s.ears = s.ears or E.take(s.me); now, some = s.lamp > 0, s.sound.abs().sum(1) > 0; said = torch.where(now, s.calls(), met).clamp(min=0); w = s.word[s.i, said]; k = (s.r(s.n) * s.nC[w]).long(); s.raw, s.called = RAW[bool(s.hid)][w, k] * some.float()[:, None], now.float(); s.sound, s.lamp = 1.4 * s.C8[w, k] * (some & ~now).float()[:, None], torch.zeros_like(s.lamp)
        def calls(s): return (s.role == 0).float().argmax(1)      # what somebody names when he calls (a liar: another)
        def pull(s, lg, felt, deaf=None): S, T = s.ears; like = S.hear(s.look, felt[:, :8] * float(s.t > 0), s.raw, s.called); return T.lean(lg.float(), like, s.look.abs().sum(2) > 0, s.called if deaf is None else s.called * ~deaf)
        def step(s, a): out = super().step(a); s.ears[1].learn(out[1], s.savour); E.give(s.me, *s.ears); return out
    return Table
def new_eye(B, f='eye_3.pt'): import body; B.eye.load_state_dict(body.Eyes(B.n, torch.load(HERE + '../eye/' + f, weights_only=True, map_location='cpu')).to(B.dev).state_dict()); B.eye.eval()      # bodies reared before 08:00 carry the eye of films only
