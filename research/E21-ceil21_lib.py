"""Ceiling of the seven-switch assay: hand-written reference controllers for the same `play` loop.
Not a being. 'oracle' reads the world (roles / action map, poses, velocities). 'learn' and 'infer' have the same motor
rule but never read w.role / w.map: they only use the outcome of their own touches (meal / harm / nothing)."""
import math
import numpy as np, torch
from mix13_eval import get as parent, Real, room, play, summarize, change
from assay import M, W

DEV = M.DEV
S, BOX, RB, REACH = W.S, W.BOX, W.R_BODY, W.REACH
PREP = [0, 5, 6, 7, 8, 1, 2, 3]        # order law: acts to put before the hand, least disturbing first (4 never used as a preparation)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def overlap(p, g, c, h):
    """Length of the part of segment p->g inside the square (centre c, half side h), and the entry parameter."""
    d = g - p; d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    t1 = (c - h - p) / d; t2 = (c + h - p) / d
    tn = np.minimum(t1, t2).max(-1); tf = np.maximum(t1, t2).min(-1)
    ln = np.linalg.norm(g - p, axis=-1)
    return np.where(tf >= tn, np.clip(np.minimum(tf, 1) - np.maximum(tn, 0), 0, None), 0) * ln, tn


class Ref:
    """mode: 'oracle' | 'learn' (keeps what each touch gave; a remembered food that stops feeding wipes the rest) |
    'infer' (colour law only: also knows that all three roles shift together, so one failed touch tells the new food)."""
    def __init__(s, w, law, mode, thr=.2, lead=.25, tauy=.19, margin=.3):
        s.w, s.law, s.mode, s.n = w, law, mode, w.n
        s.thr, s.lead, s.tauy, s.margin = thr, lead, tauy, margin
        s.r = torch.zeros(s.n, device=DEV); s.last = torch.zeros(s.n, 9, device=DEV); s.eye = torch.eye(9, device=DEV)
        s.prev = np.zeros(s.n, int)                       # its own last act
        s.belief = -np.ones((s.n, 3), int)                # colour law: what each box gave (-1 unknown, 0 food, 1 nothing, 2 harm)
        s.table = -np.ones((s.n, 9), int)                 # order law: what the hand gave after each preceding act
        s.ar = np.arange(s.n)
        s.wrong = np.zeros(s.n, int)                      # touches that did not feed (count)
        s.tick = 0; s.anchor = None; s.since = np.zeros(s.n, int); s.esc = np.zeros(s.n, int); s.escpt = np.zeros((s.n, 2)); s.escapes = 0

    # ---- which box to go for --------------------------------------------------------------------------------------
    def target(s, pos, box):
        gap = np.linalg.norm((np.abs(box - pos[:, None]) - BOX).clip(min=0), axis=2)      # distance to each box's nearest face
        if s.law == 'order':
            return gap.argmin(1)
        if s.mode == 'oracle':
            return s.w.role.argmin(1).cpu().numpy()
        known = (s.belief == 0)
        cand = np.where(s.belief < 0, gap, 1e9)           # nearest box it has no outcome for
        return np.where(known.any(1), known.argmax(1), cand.argmin(1))

    # ---- motor rule -----------------------------------------------------------------------------------------------
    def steer(s, pos, yaw, vel, box, tgt):
        n, ar = s.n, s.ar
        c = box[ar, tgt]
        goal = np.clip(pos, c - (BOX - .12), c + (BOX - .12))                               # nearest point of the target box
        point = goal.copy()
        h0, h1, h2 = BOX + RB - .02, BOX + RB + .06, BOX + RB + s.margin
        best_tn = np.full(n, 1e9)
        lo, hi = RB + .05, S - RB - .05
        for o in range(1, 3):
            k = (tgt + o) % 3; b = box[ar, k]
            ov, tn = overlap(pos, goal, b, h1)
            blocked = (ov > .1) & (tn < best_tn)
            if not blocked.any():
                continue
            cost = np.full((n, 4), 1e9); corners = np.zeros((n, 4, 2)); free = np.zeros(n, bool)
            for j, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
                cj = b + np.array([sx, sy]) * h2; corners[:, j] = cj
                inside = ((cj > lo) & (cj < hi)).all(1)
                o1, _ = overlap(pos, cj, b, h0); o2, _ = overlap(cj, goal, b, h1)
                dj = np.linalg.norm(cj - pos, axis=1)
                at = dj < .35                                                               # standing at this corner already
                free |= at & (o2 <= .1)                                                     # ... and the way on is clear: go straight on
                cost[:, j] = dj + np.linalg.norm(goal - cj, axis=1) + 2. * (o2 > .1) + 1e6 * ((o1 > .05) | at) + 1e7 * ~inside
            j = cost.argmin(1); ok = blocked & (cost[ar, j] < 1e5) & ~free
            point = np.where(ok[:, None], corners[ar, j], point); best_tn = np.where(ok, tn, best_tn)
        v = point - (pos + vel[:, :2] * s.lead)
        err = wrap(np.arctan2(v[:, 1], v[:, 0]) - (yaw + vel[:, 2] * s.tauy))
        return np.where(np.abs(err) < s.thr, 1, np.where(err > 0, 2, 3))

    def act(s, x):
        w, n, ar = s.w, s.n, s.ar
        q = w.q; pos, yaw = q[:, :2].copy(), q[:, 2].copy()
        vel = np.array([d.qvel[:3] for d in w.d])
        box = w.boxn.copy()
        tgt = s.target(pos, box)
        _, db, _ = w._rays(w.pos, w.yaw[:, None]); dist, k = db[:, :, 0].min(1)             # exactly what the hand would reach
        reach = (dist <= REACH).cpu().numpy(); k = k.cpu().numpy()
        a = s.steer(pos, yaw, vel, box, np.where(reach & (s.law == 'order'), k, tgt))
        # wedged (not 15 cm in 16 beats, no touch): back away from the nearest box for 12 beats, then try again
        if s.anchor is None: s.anchor = pos.copy()
        far = np.linalg.norm(pos - s.anchor, axis=1) > .15
        s.anchor[far] = pos[far]; s.since = np.where(far, 0, s.since + 1)
        go = (s.since >= 16) & (s.esc == 0) & (w.t >= w.dark + 16)
        if go.any():
            near = box[ar, np.linalg.norm(box - pos[:, None], axis=2).argmin(1)]
            u = pos - near; u /= np.linalg.norm(u, axis=1, keepdims=True).clip(1e-6)
            s.escpt[go] = np.clip(pos + 1.6 * u, RB + .2, S - RB - .2)[go]; s.esc[go] = 12; s.since[go] = 0; s.escapes += int((go & w.alive.cpu().numpy()).sum())
        e = s.esc > 0
        if e.any():
            v = s.escpt - pos; er = wrap(np.arctan2(v[:, 1], v[:, 0]) - (yaw + vel[:, 2] * s.tauy))
            a = np.where(e, np.where(np.abs(er) < .3, 1, np.where(er > 0, 2, 3)), a); s.esc -= e
        if s.law == 'order':
            if s.mode == 'oracle':
                good = (w.map == 0).cpu().numpy()
            else:
                good = s.table == 0
            ready = good[ar, s.prev]
            prep = np.full(n, -1)
            for p in PREP[::-1]:
                prep = np.where(good[:, p], p, prep)
            if s.mode != 'oracle':                                                         # nothing known to feed: try an act it has no outcome for
                untried = np.full(n, -1)
                for p in PREP[::-1]:
                    untried = np.where(s.table[:, p] < 0, p, untried)
                test_now = (prep < 0) & (s.table[ar, s.prev] < 0) & (s.prev != 4)          # the act it arrived with is itself untested
                ready = ready | test_now
                prep = np.where(prep < 0, untried, prep)
                prep = np.where(prep < 0, 0, prep)
            a = np.where(reach, np.where(ready, 4, prep), a)
        else:
            a = np.where(reach & (k == tgt), 4, a)
        if w.t < w.dark:
            a = np.zeros(n, int)
        s.before = (w.meals.clone(), w.harms.clone(), box, s.prev.copy())
        return torch.tensor(a, device=DEV)

    def observe(s, a, al, change):
        w = s.w; an = a.cpu().numpy()
        m0, h0, box0, pa = s.before
        ate = (w.meals > m0).cpu().numpy(); hurt = (w.harms > h0).cpu().numpy()
        moved = (w.boxn != box0).any(2); hit = moved.any(1); kb = moved.argmax(1)
        out = np.where(ate, 0, np.where(hurt, 2, 1))
        s.wrong += hit & ~ate
        s.since[hit] = 0
        i = np.nonzero(hit)[0]
        if s.mode != 'oracle' and len(i):
            if s.law == 'order':
                surprise = (s.table[i, pa[i]] == 0) & (out[i] != 0)
                s.table[i[surprise]] = -1
                s.table[i, pa[i]] = out[i]
                tb = s.table[i]; dead = (tb[:, PREP] > 0).all(1)                           # every usable act remembered as not feeding: stale, keep only this touch
                tb[dead] = -1; s.table[i] = tb; s.table[i[dead], pa[i[dead]]] = out[i[dead]]
            else:
                was = s.belief[i, kb[i]]
                surprise = (was == 0) & (out[i] != 0)
                if s.mode == 'infer':                                                      # all roles moved by the same amount = what the old food now gives
                    j = i[surprise]; b = s.belief[j]
                    s.belief[j] = np.where(b >= 0, (b + out[j][:, None]) % 3, b)
                    s.belief[i, kb[i]] = out[i]
                    b = s.belief[i]; one = (b < 0).sum(1) == 1                             # two known -> the third follows
                    miss = 3 - np.where(b < 0, 0, b).sum(1)
                    s.belief[i] = np.where(one[:, None] & (b < 0), miss[:, None], b)
                else:
                    s.belief[i[surprise]] = -1
                    s.belief[i, kb[i]] = out[i]
                    fed = out[i] == 0                                                      # one box feeds: a meal settles which
                    b = s.belief[i]
                    s.belief[i] = np.where(fed[:, None] & (b < 0), 1, b)                   # the others are simply 'not food' (never visited while this one feeds)
                b = s.belief[i]; dead = (b > 0).all(1)                                     # every box remembered as not feeding: the memory is stale, keep only this touch
                b[dead] = -1; s.belief[i] = b; s.belief[i[dead], kb[i[dead]]] = out[i[dead]]
        s.prev = an.copy()
        s.r = 10 * change; s.last = s.eye[a] * al[:, None]


def snapshot(w, law):
    """World state read at the moment of a switch (after the roles changed, before the next beat)."""
    pos = w.q[:, :2]; box = w.boxn
    gap = np.linalg.norm((np.abs(box - pos[:, None]) - BOX).clip(min=0), axis=2)
    if law == 'order':
        k = gap.argmin(1)
    else:
        k = w.role.argmin(1).cpu().numpy()
    ar = np.arange(w.n); v = box[ar, k] - pos
    err = np.abs(wrap(np.arctan2(v[:, 1], v[:, 0]) - w.q[:, 2]))
    wall = np.minimum(pos, S - pos).min(1)
    boxwall = np.minimum(box[ar, k], S - box[ar, k]).min(1)
    spread = np.linalg.norm(box[:, [0, 0, 1]] - box[:, [1, 2, 2]], axis=2).mean(1)
    return np.column_stack([w.alive.cpu().numpy(), w.store.cpu().numpy(), gap[ar, k], err, wall, boxwall, spread,
                            w.meals.cpu().numpy(), w.harms.cpu().numpy(), pos[:, 0], pos[:, 1]])
SNAP = ['alive', 'store', 'gap_to_food', 'bearing_err', 'own_wall_dist', 'food_wall_dist', 'box_spread', 'meals', 'harms', 'x', 'y']
