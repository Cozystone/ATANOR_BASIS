"""rule_dusk.py   (seat 기억, 12-30 08:55)   RULE=rule_dusk: how a home's child learns, the shorter law.  By day she lives, with all her memory, and no link moves.  In the evening the day comes back: its pieces are gone through again from an EMPTY mind and learnt from (night/live/relived.py, the same place the flock of join_life3.py calls), then the night of the home (rule_join.py: to do with an empty memory what she did there with a full one), then the looks of the day are thrown away.
  HOLD=256   pieces of DREAM=64 looks are held of a day, any piece as likely as any other however long the day was (5.7 MB that never grow ; LIFE.day, one place written at a time ; gone in the morning)      ROUNDS=4 PIECE=32 TIMES=10
Nobody tells her where a door is: the pieces are cut by the clock.  All else (what childhood holds, the night, going back after a bad evening, being put off and on) is rule_join.py's."""
import os, torch, numpy as np, rule_join as R, relived
from rule_join import E, J, DEV, OP, ENV, EP
HOLD, ROUNDS, PIECE, LOOKS, WIDE = ENV('HOLD', 256), ENV('ROUNDS', 4), ENV('PIECE', 32), ENV('DREAM', 64), 56 + J.GV + 1 + 4; R.TIMES = ENV('TIMES', 10.)
class Learner(R.Learner):
    def __init__(s, *a, **k): super().__init__(*a, **k); s.day, s.now, s.went = torch.zeros(HOLD, LOOKS, WIDE), [], 0      # day: what is held ; now: the looks of this minute ; went: pieces gone by since the morning
    # ---- while she lives
    def waking(s, b): pass      # she will begin from nothing: no memory need be held for it
    def held(s, b, L):
        super().held(b, L)
        if not s.on: s.now = []; return
        s.now.append(torch.cat([s.rows[-1], s.more[-1]], 1).cpu())
        if len(s.now) < LOOKS: return
        k = s.went if s.went < HOLD else int(torch.randint(0, s.went + 1, (1,), generator=s.ng)); s.went += 1
        if k < HOLD: s.day[k] = torch.cat(s.now); s.put(k)
        s.now = []
    def learn(s): pass      # nothing by day
    # ---- in the evening
    def push(s, th, k, o, cnt=None, start=None):
        g = E.push(th, *k[:11], o, cnt=cnt, start=start, FT=k[11], pull=k[12])
        for q in R.FAST: g[:, q] = 0.
        return g
    @torch.no_grad()
    def bed(s, life=None):
        s.was_ = {k: R.copy_(v) for k, v in s.T.state().items()}; n = min(s.went, HOLD)
        if n >= PIECE:
            q = s.day[:n].permute(1, 0, 2)[None].to(DEV); c = lambda x: x.contiguous(); y = relived.again(E, J, OP, s.T, s.th, s.opts, dict(X=c(q[..., :51]), a=c(q[..., 51].to(torch.uint8)), r=c(q[..., 52]), s=c(q[..., 53]), lp=c(q[..., 54]), FT=c(q[..., 56:-4]), PL=c(q[..., -4:])), s.push, s.S0, s.V0, R.TIMES * s.step, ROUNDS, PIECE, EP, s.g); s.n += 1; s.said = [s.said[0] + float(y['spread'][0]), s.said[1] + float(y['would'][0]), s.said[2] + 1]
        T, more = s.T, s.T.evening; T.evening = lambda w, *a: more(w, *a, rooms=PIECE * LOOKS / 64) if T.nd else None
        try: super().bed(life)
        finally: del T.evening
        s.was = s.was_; s.now, s.went = [], 0      # the day is thrown away
    # ---- what has to outlive the machine
    def axes(s, file):
        super().axes(file); s.file_day = file.replace('.axes', '') + '.day'; size = HOLD * LOOKS * WIDE * 4
        if os.path.exists(s.file_day) and os.path.getsize(s.file_day) == size: s.day = torch.from_numpy(np.fromfile(s.file_day, dtype=np.float32).reshape(HOLD, LOOKS, WIDE))
        else: s.day.numpy().tofile(s.file_day)
    def put(s, k):
        with open(s.file_day, 'r+b') as f: f.seek(k * LOOKS * WIDE * 4); f.write(s.day[k].numpy().tobytes())
    def keep(s): return dict(super().keep(), now=torch.cat(s.now) if s.now else None, went=s.went)
    def back(s, z): super().back(z); s.now = list(z['now'].split(1)) if z.get('now') is not None else []; s.went = z.get('went', 0)
    def again(s): super().again(); s.now, s.went = [], 0
